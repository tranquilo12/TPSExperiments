// Run after build.py. Use an installed Playwright and its local Chromium.
const fs = require('node:fs');
const path = require('node:path');
const {pathToFileURL, fileURLToPath} = require('node:url');
const {chromium} = require(require.resolve('@playwright/test', {
  paths: [__dirname, path.join(process.env.HOME, 'Projects/personal-website/shriramsunder-site')]
}));
const shots = process.env.LOG_SCREENSHOTS;
const files = ['part-1','part-2','part-3','index','about'];

async function printBook(browser) {
  const page = await browser.newPage();
  await page.route(/^https?:/, route => route.abort());
  const problems = [];
  for (const stem of files) {
    await page.goto(pathToFileURL(path.join(__dirname,stem+'.html')).href);
    await page.evaluate(() => document.fonts.ready);
    for (const colorScheme of ['light','dark']) {
      await page.emulateMedia({media:'screen',colorScheme});
      for (const width of [320,390,560,728,768,1100]) {
        await page.setViewportSize({width,height:920});
        if (stem === 'part-1' && width === 390) {
          const valid = await page.evaluate(() => {
            const slider = document.querySelector('#first-value');
            const [up,gate] = document.querySelector('.math').tBodies[0].rows;
            for (let i=0; i<=6; i++) {
              slider.value = i;
              slider.dispatchEvent(new Event('input'));
              if (Number(up.cells[4].textContent) !== 4*i+3+2 || Number(gate.cells[4].textContent) !== i+6+3) return false;
            }
            document.querySelector('#restore').click();
            if (slider.value!=='2' || up.cells[4].textContent!=='13' || gate.cells[4].textContent!=='11') return false;
            slider.value = '5';
            slider.dispatchEvent(new Event('input'));
            window.dispatchEvent(new Event('beforeprint'));
            if (up.cells[4].textContent!=='13' || gate.cells[4].textContent!=='11') return false;
            window.dispatchEvent(new Event('afterprint'));
            if (up.cells[4].textContent!=='25' || gate.cells[4].textContent!=='14') return false;
            document.querySelector('#restore').click();
            return slider.value==='2' && up.cells[4].textContent==='13' && gate.cells[4].textContent==='11';
          });
          if (!valid) problems.push([stem,colorScheme,'dot product']);
        }
        const issues = await page.evaluate(() => {
          const wide = [...document.querySelectorAll('table, .row, code, .steps, nav, .chart, td, th, svg')].filter(
            el => el.clientWidth && el.scrollWidth > el.clientWidth+2).map(el => el.textContent.slice(0,40));
          if (document.documentElement.scrollWidth > innerWidth) wide.push('viewport');
          return wide;
        });
        if (issues.length) problems.push([stem,colorScheme,width,issues]);
        if (shots) {
          fs.mkdirSync(shots, {recursive: true});
          if (width === 1100) {
            await page.screenshot({path:path.join(shots, `${stem}-${colorScheme}-1100.png`), fullPage:true});
          } else if (width === 390) {
            const samples = {index:['why','achievement','part-1','next'], about:['author','workbench'],
              'part-1':['first-draft','verification','shared-input','turbo'],
              'part-2':['same-prompts','token-scores','cutoff'], 'part-3':['contents','four-users','training','list-selection','output']};
            for (const id of samples[stem]) {
              await page.locator('#'+id).screenshot({path:path.join(shots, `${stem}-${id}-${colorScheme}-390.png`)});
            }
          }
        }
      }
    }
    if (stem === 'index' || stem === 'about') continue;
    await page.emulateMedia({media:'print',colorScheme:'light'});
    await page.setViewportSize({width:816,height:1056});
    const spaces = await page.evaluate(async () => {
      await document.fonts.ready;
      // Keep external file paths out of a standalone PDF. Preserve its internal links.
      for (const link of document.querySelectorAll('a[href]:not([href^="#"])')) link.removeAttribute('href');
      return [...document.querySelectorAll('.sheet')].map(s => {
        const foot = s.querySelector('footer').getBoundingClientRect().top;
        const end = Math.max(...[...s.children].filter(x => x.tagName!=='FOOTER' && x.offsetHeight)
          .map(el => el.getBoundingClientRect().bottom));
        return [s.id, Math.floor(foot-end)];
      });
    });
    console.log(stem,spaces.map(([id,px])=>id+' '+px).join(', '));
    for (const [id,px] of spaces) if (px<12) problems.push([stem,id,'folio clearance',px]);
    if (spaces.every(([,px])=>px>=12)) {
      await page.pdf({path:path.join(__dirname,stem+'.pdf'),preferCSSPageSize:true,printBackground:true,
        tagged:true,outline:true});
    }
  }
  // Validate every source file, series link and local fragment after all three books exist.
  for (const stem of files) {
    await page.goto(pathToFileURL(path.join(__dirname,stem+'.html')).href);
    const links = await page.locator('a').evaluateAll(nodes => nodes.map(node => node.href));
    for (const href of new Set(links)) {
      const url = new URL(href);
      const target = fileURLToPath(url);
      if (!fs.existsSync(target)) problems.push([stem,'missing',target]);
      else if (url.hash && target.endsWith('.html') && !fs.readFileSync(target,'utf8').includes('id="'+url.hash.slice(1)+'"'))
        problems.push([stem,'missing anchor',url.hash]);
    }
    console.log(stem,links.length,'links');
  }
  if (problems.length) throw new Error(JSON.stringify(problems));
}
function findBrowser() {
  if (fs.existsSync(chromium.executablePath())) return undefined;
  const cache = path.join(process.env.HOME, 'Library/Caches/ms-playwright');
  if (fs.existsSync(cache)) {
    for (const dir of fs.readdirSync(cache).filter(d => d.startsWith('chromium_headless_shell-')).sort().reverse()) {
      const bin = path.join(cache, dir, 'chrome-headless-shell-mac-arm64/chrome-headless-shell');
      if (fs.existsSync(bin)) return bin;
    }
  }
  const chrome = '/Applications/Google Chrome.app/Contents/MacOS/Google Chrome';
  return fs.existsSync(chrome) ? chrome : undefined;
}
(async () => {
  const executablePath = findBrowser();
  const browser = await chromium.launch(executablePath ? {executablePath} : {});
  try { await printBook(browser); } finally { await browser.close(); }
})().catch(err => {console.error(err); process.exitCode=1;});
