import Foundation
import IOKit
import Darwin

// Rootless Apple Silicon hardware telemetry sampler (2 Hz JSONL on stdout).
// Uses libIOReport.dylib ("Energy Model" + "GPU Stats/GPUPH"), IOAccelerator,
// Mach VM stats, sysctl swap/pressure, and ProcessInfo.thermalState.

private func monotonicSeconds() -> Double {
    var ts = timespec()
    clock_gettime(CLOCK_UPTIME_RAW, &ts)
    return Double(ts.tv_sec) + Double(ts.tv_nsec) / 1e9
}

private func sysctlString(_ name: String) -> String? {
    var size: size_t = 0
    guard sysctlbyname(name, nil, &size, nil, 0) == 0, size > 0 else { return nil }
    var buf = [CChar](repeating: 0, count: size)
    guard sysctlbyname(name, &buf, &size, nil, 0) == 0 else { return nil }
    return String(cString: buf)
}

private func sysctlUInt64(_ name: String) -> UInt64? {
    var val: UInt64 = 0
    var size = MemoryLayout<UInt64>.size
    guard sysctlbyname(name, &val, &size, nil, 0) == 0 else { return nil }
    return val
}

private func sysctlInt32(_ name: String) -> Int32? {
    var val: Int32 = 0
    var size = MemoryLayout<Int32>.size
    guard sysctlbyname(name, &val, &size, nil, 0) == 0 else { return nil }
    return val
}

private func readSwapUsage() -> (used: UInt64, total: UInt64) {
    var xsw = xsw_usage()
    var size = MemoryLayout<xsw_usage>.size
    guard sysctlbyname("vm.swapusage", &xsw, &size, nil, 0) == 0 else { return (0, 0) }
    return (xsw.xsu_used, xsw.xsu_total)
}

private struct VMStats {
    var appBytes: UInt64 = 0
    var wiredBytes: UInt64 = 0
    var compressedBytes: UInt64 = 0
    var swapins: UInt64 = 0
    var swapouts: UInt64 = 0
}

private func readVMStats() -> VMStats {
    var stats = vm_statistics64()
    var count = mach_msg_type_number_t(
        MemoryLayout<vm_statistics64_data_t>.stride / MemoryLayout<integer_t>.stride
    )
    let kr = withUnsafeMutablePointer(to: &stats) { ptr in
        ptr.withMemoryRebound(to: integer_t.self, capacity: Int(count)) { intPtr in
            host_statistics64(mach_host_self(), HOST_VM_INFO64, intPtr, &count)
        }
    }
    guard kr == KERN_SUCCESS else { return VMStats() }
    let ps = UInt64(vm_kernel_page_size)
    let internalPages = UInt64(stats.internal_page_count)
    let purgeablePages = UInt64(stats.purgeable_count)
    let appPages = internalPages > purgeablePages ? (internalPages - purgeablePages) : 0
    return VMStats(
        appBytes: appPages * ps,
        wiredBytes: UInt64(stats.wire_count) * ps,
        compressedBytes: UInt64(stats.compressor_page_count) * ps,
        swapins: UInt64(stats.swapins),
        swapouts: UInt64(stats.swapouts)
    )
}

private struct AccelStats {
    var devicePct: Double = 0
    var rendererPct: Double = 0
    var allocBytes: UInt64 = 0
    var inUseBytes: UInt64 = 0
}

private func readIOAccelerator() -> AccelStats {
    var out = AccelStats()
    guard let matching = IOServiceMatching("IOAccelerator") else { return out }
    var iter: io_iterator_t = 0
    guard IOServiceGetMatchingServices(kIOMainPortDefault, matching, &iter) == KERN_SUCCESS else { return out }
    defer { IOObjectRelease(iter) }
    var service = IOIteratorNext(iter)
    while service != 0 {
        defer {
            IOObjectRelease(service)
            service = IOIteratorNext(iter)
        }
        var propsRef: Unmanaged<CFMutableDictionary>?
        if IORegistryEntryCreateCFProperties(service, &propsRef, kCFAllocatorDefault, 0) == KERN_SUCCESS,
           let dict = propsRef?.takeRetainedValue() as? [String: Any],
           let perf = dict["PerformanceStatistics"] as? [String: Any] {
            if let v = (perf["Device Utilization %"] as? NSNumber)?.doubleValue {
                out.devicePct = max(out.devicePct, min(100, max(0, v)))
            }
            if let v = (perf["Renderer Utilization %"] as? NSNumber)?.doubleValue {
                out.rendererPct = max(out.rendererPct, min(100, max(0, v)))
            }
            if let v = (perf["Alloc system memory"] as? NSNumber)?.uint64Value {
                out.allocBytes = max(out.allocBytes, v)
            }
            if let v = (perf["In use system memory"] as? NSNumber)?.uint64Value {
                out.inUseBytes = max(out.inUseBytes, v)
            }
        }
    }
    return out
}

final class IOReportSampler {
    struct Sample {
        var dt: Double = 0
        var gpuJoules: Double = 0
        var cpuJoules: Double = 0
        var aneJoules: Double = 0
        var dramJoules: Double = 0
        var gpuFreqMHz: Double?
        var gpuActivePct: Double?
    }

    private typealias CopyChannelsInGroupFn = @convention(c) (CFString?, CFString?, UInt64, UInt64, UInt64) -> Unmanaged<CFMutableDictionary>?
    private typealias MergeChannelsFn = @convention(c) (CFMutableDictionary, CFMutableDictionary, CFTypeRef?) -> Void
    private typealias CreateSubscriptionFn = @convention(c) (UnsafeMutableRawPointer?, CFMutableDictionary, UnsafeMutablePointer<Unmanaged<CFMutableDictionary>?>, UInt64, CFTypeRef?) -> UnsafeMutableRawPointer?
    private typealias CreateSamplesFn = @convention(c) (UnsafeMutableRawPointer, CFMutableDictionary, CFTypeRef?) -> Unmanaged<CFDictionary>?
    private typealias CreateSamplesDeltaFn = @convention(c) (CFDictionary, CFDictionary, CFTypeRef?) -> Unmanaged<CFDictionary>?
    private typealias GetStringFn = @convention(c) (CFDictionary) -> Unmanaged<CFString>?
    private typealias SimpleIntFn = @convention(c) (CFDictionary, Int32) -> Int64
    private typealias StateCountFn = @convention(c) (CFDictionary) -> Int32
    private typealias StateNameFn = @convention(c) (CFDictionary, Int32) -> Unmanaged<CFString>?
    private typealias StateResFn = @convention(c) (CFDictionary, Int32) -> Int64

    private var handle: UnsafeMutableRawPointer?
    private var subscription: UnsafeMutableRawPointer?
    private var subscribedChannels: CFMutableDictionary?
    private var prevSample: CFDictionary?
    private var prevMono: Double = 0

    private var fnCreateSamples: CreateSamplesFn?
    private var fnCreateDelta: CreateSamplesDeltaFn?
    private var fnGetGroup: GetStringFn?
    private var fnGetName: GetStringFn?
    private var fnGetUnit: GetStringFn?
    private var fnSimpleInt: SimpleIntFn?
    private var fnStateCount: StateCountFn?
    private var fnStateName: StateNameFn?
    private var fnStateRes: StateResFn?
    private let gpuPStateMHz: [Double]

    init?() {
        guard let h = dlopen("/usr/lib/libIOReport.dylib", RTLD_LAZY) else { return nil }
        self.handle = h
        func sym<T>(_ name: String, as type: T.Type) -> T? {
            guard let ptr = dlsym(h, name) else { return nil }
            return unsafeBitCast(ptr, to: type)
        }
        guard let copyInGroup = sym("IOReportCopyChannelsInGroup", as: CopyChannelsInGroupFn.self),
              let mergeChannels = sym("IOReportMergeChannels", as: MergeChannelsFn.self),
              let createSub = sym("IOReportCreateSubscription", as: CreateSubscriptionFn.self),
              let createSamples = sym("IOReportCreateSamples", as: CreateSamplesFn.self),
              let createDelta = sym("IOReportCreateSamplesDelta", as: CreateSamplesDeltaFn.self),
              let getGroup = sym("IOReportChannelGetGroup", as: GetStringFn.self),
              let getName = sym("IOReportChannelGetChannelName", as: GetStringFn.self),
              let getUnit = sym("IOReportChannelGetUnitLabel", as: GetStringFn.self),
              let simpleInt = sym("IOReportSimpleGetIntegerValue", as: SimpleIntFn.self),
              let stateCount = sym("IOReportStateGetCount", as: StateCountFn.self),
              let stateName = sym("IOReportStateGetNameForIndex", as: StateNameFn.self),
              let stateRes = sym("IOReportStateGetResidency", as: StateResFn.self) else {
            dlclose(h)
            return nil
        }
        self.fnCreateSamples = createSamples
        self.fnCreateDelta = createDelta
        self.fnGetGroup = getGroup
        self.fnGetName = getName
        self.fnGetUnit = getUnit
        self.fnSimpleInt = simpleInt
        self.fnStateCount = stateCount
        self.fnStateName = stateName
        self.fnStateRes = stateRes
        self.gpuPStateMHz = IOReportSampler.readPMGRGPUFreqsMHz()

        guard let energyCh = copyInGroup("Energy Model" as CFString, nil, 0, 0, 0)?.takeRetainedValue() else {
            dlclose(h)
            return nil
        }
        if let gpuStatsCh = copyInGroup("GPU Stats" as CFString, "GPU Performance States" as CFString, 0, 0, 0)?.takeRetainedValue() {
            mergeChannels(energyCh, gpuStatsCh, nil)
        }
        var subChRef: Unmanaged<CFMutableDictionary>?
        guard let sub = createSub(nil, energyCh, &subChRef, 0, nil),
              let subCh = subChRef?.takeRetainedValue() else {
            dlclose(h)
            return nil
        }
        self.subscription = sub
        self.subscribedChannels = subCh
        if let initial = createSamples(sub, subCh, nil)?.takeRetainedValue() {
            self.prevSample = initial
            self.prevMono = monotonicSeconds()
        }
    }

    private func toJoules(_ raw: Int64, unit: String) -> Double {
        let v = Double(max(0, raw))
        switch unit {
        case "nJ": return v / 1e9
        case "uJ": return v / 1e6
        case "mJ": return v / 1e3
        default: return v / 1e9
        }
    }

    func sample(listChannels: Bool = false) -> (Sample, [String])? {
        guard let sub = subscription,
              let subCh = subscribedChannels,
              let createSamples = fnCreateSamples,
              let createDelta = fnCreateDelta,
              let getGroup = fnGetGroup,
              let getName = fnGetName,
              let getUnit = fnGetUnit,
              let simpleInt = fnSimpleInt,
              let stateCount = fnStateCount,
              let stateName = fnStateName,
              let stateRes = fnStateRes else { return nil }

        let now = monotonicSeconds()
        guard let cur = createSamples(sub, subCh, nil)?.takeRetainedValue() else { return nil }
        defer {
            self.prevSample = cur
            self.prevMono = now
        }
        guard let prev = prevSample else { return nil }
        let dt = now - prevMono
        guard dt > 0.01 else { return nil }

        guard let delta = createDelta(prev, cur, nil)?.takeRetainedValue() else { return nil }
        let dict = delta as NSDictionary
        guard let channels = dict["IOReportChannels"] as? [CFDictionary] else { return nil }

        var res = Sample(dt: dt)
        var names: [String] = []
        for ch in channels {
            let group = (getGroup(ch)?.takeUnretainedValue() as String?) ?? ""
            let name = (getName(ch)?.takeUnretainedValue() as String?) ?? ""
            let unit = (getUnit(ch)?.takeUnretainedValue() as String?)?.trimmingCharacters(in: .whitespaces) ?? ""
            if listChannels { names.append("\(group)/\(name)[\(unit)]") }

            if group == "Energy Model" {
                let j = toJoules(simpleInt(ch, 0), unit: unit)
                if name == "GPU Energy" {
                    res.gpuJoules += j
                } else if name == "CPU Energy" {
                    res.cpuJoules += j
                } else if name.hasPrefix("ANE") {
                    res.aneJoules += j
                } else if name == "DRAM" || name == "GPU SRAM" || name.contains("DRAM") {
                    res.dramJoules += j
                }
            } else if group == "GPU Stats" && name == "GPUPH" {
                let cnt = stateCount(ch)
                if cnt > 0 {
                    var totalTicks = 0.0
                    var activeTicks = 0.0
                    var weightedMHz = 0.0
                    for idx in 0..<cnt {
                        let sName = (stateName(ch, idx)?.takeUnretainedValue() as String?) ?? ""
                        let r = Double(max(0, stateRes(ch, idx)))
                        totalTicks += r
                        if sName != "OFF" && sName != "IDLE" && sName != "DOWN" {
                            activeTicks += r
                            if sName.hasPrefix("P"), let pNum = Int(sName.dropFirst()), pNum >= 1 {
                                let pIdx = pNum - 1
                                if pIdx < gpuPStateMHz.count {
                                    weightedMHz += r * gpuPStateMHz[pIdx]
                                }
                            }
                        }
                    }
                    if totalTicks > 0 {
                        res.gpuActivePct = min(100, max(0, (activeTicks / totalTicks) * 100.0))
                        res.gpuFreqMHz = (activeTicks > 0 && weightedMHz > 0) ? (weightedMHz / activeTicks) : 0
                    }
                }
            }
        }
        return (res, names)
    }

    private static func readPMGRGPUFreqsMHz() -> [Double] {
        guard let matching = IOServiceNameMatching("pmgr") else { return [] }
        let service = IOServiceGetMatchingService(kIOMainPortDefault, matching)
        guard service != 0 else { return [] }
        defer { IOObjectRelease(service) }
        guard let prop = IORegistryEntryCreateCFProperty(service, "voltage-states9" as CFString, kCFAllocatorDefault, 0)?.takeRetainedValue(),
              let data = prop as? Data else { return [] }
        var freqs: [Double] = []
        var offset = 0
        while offset + 8 <= data.count {
            let hz: UInt32 = data.withUnsafeBytes { $0.loadUnaligned(fromByteOffset: offset, as: UInt32.self) }
            if hz > 0 { freqs.append(Double(hz) / 1_000_000.0) }
            offset += 8
        }
        return freqs
    }
}

private func thermalName(_ s: ProcessInfo.ThermalState) -> String {
    switch s {
    case .nominal: return "nominal"
    case .fair: return "fair"
    case .serious: return "serious"
    case .critical: return "critical"
    @unknown default: return "unknown"
    }
}

private func pressureName(_ code: Int32?) -> String {
    switch code {
    case 1: return "normal"
    case 2: return "warn"
    case 4: return "critical"
    default: return "unknown"
    }
}

// CLI args: hw_telemetry [interval_ms=500] [--list-channels]
let args = CommandLine.arguments
let intervalMs = args.count > 1 ? (Int(args[1]) ?? 500) : 500
let listChannels = args.contains("--list-channels")
let oneshot = args.contains("--oneshot")

setbuf(stdout, nil)
signal(SIGINT) { _ in exit(0) }
signal(SIGTERM) { _ in exit(0) }

let io = IOReportSampler()
var first = true

while true {
    usleep(useconds_t(max(50, intervalMs) * 1000))
    let tMono = monotonicSeconds()
    let tWall = Date().timeIntervalSince1970
    let accel = readIOAccelerator()
    let vm = readVMStats()
    let swap = readSwapUsage()
    let freePct = Int(sysctlInt32("kern.memorystatus_level") ?? -1)
    let pressure = pressureName(sysctlInt32("kern.memorystatus_vm_pressure_level"))
    let thermal = thermalName(ProcessInfo.processInfo.thermalState)

    var record: [String: Any] = [
        "t_mono": tMono,
        "t_wall": tWall,
        "gpu_device_pct": accel.devicePct,
        "gpu_renderer_pct": accel.rendererPct,
        "gpu_in_use_gb": Double(accel.inUseBytes) / 1073741824.0,
        "wired_gb": Double(vm.wiredBytes) / 1073741824.0,
        "compressed_gb": Double(vm.compressedBytes) / 1073741824.0,
        "swap_used_mb": Double(swap.used) / 1048576.0,
        "swapins": vm.swapins,
        "swapouts": vm.swapouts,
        "free_percent": freePct,
        "memory_pressure": pressure,
        "thermal_state": thermal,
    ]

    if let (rep, chNames) = io?.sample(listChannels: listChannels && first) {
        record["dt_s"] = rep.dt
        record["gpu_joules"] = rep.gpuJoules
        record["gpu_watts"] = rep.gpuJoules / rep.dt
        record["cpu_joules"] = rep.cpuJoules
        record["cpu_watts"] = rep.cpuJoules / rep.dt
        record["ane_joules"] = rep.aneJoules
        record["dram_joules"] = rep.dramJoules
        record["dram_watts"] = rep.dramJoules / rep.dt
        if let mhz = rep.gpuFreqMHz { record["gpu_freq_mhz"] = mhz }
        if let act = rep.gpuActivePct { record["gpu_ioreport_active_pct"] = act }
        if listChannels && first { record["channels"] = chNames }
    }
    first = false

    if let data = try? JSONSerialization.data(withJSONObject: record, options: []),
       let line = String(data: data, encoding: .utf8) {
        print(line)
    }
    if oneshot { break }
}
