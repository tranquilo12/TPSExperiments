// The printed illustration always uses the starting input, even after a reader moves the slider.
(() => {
  const slider = document.querySelector('#first-value');
  const table = document.querySelector('.math');
  const note = document.querySelector('#sums');
  const initial = Number(slider.defaultValue);
  function compute(x) {
    table.tHead.rows[0].cells[1].textContent = '× ' + x;
    const [up, gate] = table.tBodies[0].rows;
    up.cells[1].textContent = '4 × ' + x;
    gate.cells[1].textContent = '1 × ' + x;
    up.cells[4].textContent = 4*x + 5;
    gate.cells[4].textContent = x + 9;
    note.textContent = 'The value is ' + 4*x + ' + 3 + 2. The gate starts with ' + x + ' + 6 + 3.';
    document.querySelector('#results').textContent = 'Input ' + x + '. Value ' + (4*x+5) + '. Gate ' + (x+9) + '.';
  }
  slider.addEventListener('input', () => compute(Number(slider.value)));
  document.querySelector('#restore').addEventListener('click', () => {
    slider.value = initial;
    compute(initial);
  });
  window.addEventListener('beforeprint', () => compute(initial));
  window.addEventListener('afterprint', () => compute(Number(slider.value)));
})();
