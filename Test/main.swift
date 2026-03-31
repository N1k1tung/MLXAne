import Foundation
import MLX
import MLXRandom
import MLXLMCommon
import CoreImage

struct BenchConfig {
    let warmup: Int
    let iterations: Int
    let syncEachIteration: Bool
    let rows: Int
    let cols: Int
    let matmulK: Int

    static func intEnv(_ key: String, _ fallback: Int, min minValue: Int = 1) -> Int {
        guard let raw = ProcessInfo.processInfo.environment[key], let value = Int(raw) else {
            return fallback
        }
        return max(minValue, value)
    }

    static func boolEnv(_ key: String, _ fallback: Bool) -> Bool {
        guard let raw = ProcessInfo.processInfo.environment[key] else {
            return fallback
        }
        return raw != "0"
    }

    static let `default` = BenchConfig(
        warmup: intEnv("ANE_BENCH_WARMUP", 3, min: 0),
        iterations: intEnv("ANE_BENCH_ITERS", 200),
        syncEachIteration: boolEnv("ANE_BENCH_SYNC_EACH", true),
        rows: intEnv("ANE_BENCH_ROWS", 128),
        cols: intEnv("ANE_BENCH_COLS", 128),
        matmulK: intEnv("ANE_BENCH_MATMUL_K", 128)
    )
}

struct BenchContext {
    let binaryA: MLXArray
    let binaryB: MLXArray
    let unary: MLXArray
    let castInput: MLXArray
    let matA: MLXArray
    let matB: MLXArray
    let concatA: MLXArray
    let concatB: MLXArray
    let squeezeInput: MLXArray
    let sliceInput: MLXArray
    let reshapeTarget: [Int]
    let sliceRowRange: Range<Int>
    let sliceColRange: Range<Int>
}

struct OpSpec {
    let name: String
    let run: (BenchContext, StreamOrDevice) -> MLXArray
}

func leftPadded(_ text: String, width: Int = 20) -> String {
    if text.count >= width {
        return text
    }
    return text + String(repeating: " ", count: width - text.count)
}

func makeContext(stream: StreamOrDevice, cfg: BenchConfig) -> BenchContext {
    let r = cfg.rows
    let c = cfg.cols
    let k = cfg.matmulK
    let halfRows = max(2, r / 2)

    let binaryA = MLXRandom.uniform(-1.0 ..< 1.0, [r, c], key: MLXRandom.key(11), stream: stream)
        .asType(.float32, stream: stream)
    let binaryB = MLXRandom.uniform(0.5 ..< 1.5, [r, c], key: MLXRandom.key(13), stream: stream)
        .asType(.float32, stream: stream)
    let unary = MLXRandom.uniform(-3.0 ..< 3.0, [r, c], key: MLXRandom.key(17), stream: stream)
        .asType(.float32, stream: stream)
    let castInput = MLXRandom.uniform(-3.0 ..< 3.0, [r, c], key: MLXRandom.key(19), stream: stream)
        .asType(.float16, stream: stream)
    let matA = MLXRandom.uniform(-1.0 ..< 1.0, [r, k], key: MLXRandom.key(23), stream: stream)
        .asType(.float32, stream: stream)
    let matB = MLXRandom.uniform(-1.0 ..< 1.0, [k, c], key: MLXRandom.key(29), stream: stream)
        .asType(.float32, stream: stream)
    let concatA = MLXRandom.uniform(-1.0 ..< 1.0, [halfRows, c], key: MLXRandom.key(31), stream: stream)
        .asType(.float32, stream: stream)
    let concatB = MLXRandom.uniform(-1.0 ..< 1.0, [halfRows, c], key: MLXRandom.key(37), stream: stream)
        .asType(.float32, stream: stream)
    let squeezeInput = MLXRandom.uniform(-1.0 ..< 1.0, [1, r, c], key: MLXRandom.key(41), stream: stream)
        .asType(.float32, stream: stream)
    let sliceInput = MLXRandom.uniform(-1.0 ..< 1.0, [r, c], key: MLXRandom.key(43), stream: stream)
        .asType(.float32, stream: stream)

    eval(binaryA, binaryB, unary, castInput, matA, matB, concatA, concatB, squeezeInput, sliceInput)
    stream.stream.synchronize()

    let rowStart = max(0, r / 8)
    let rowEnd = min(r, r - rowStart)
    let colStart = max(0, c / 8)
    let colEnd = min(c, c - colStart)
    let reshapeTarget = [max(1, r * c)]

    return BenchContext(
        binaryA: binaryA,
        binaryB: binaryB,
        unary: unary,
        castInput: castInput,
        matA: matA,
        matB: matB,
        concatA: concatA,
        concatB: concatB,
        squeezeInput: squeezeInput,
        sliceInput: sliceInput,
        reshapeTarget: reshapeTarget,
        sliceRowRange: rowStart ..< rowEnd,
        sliceColRange: colStart ..< colEnd
    )
}

func supportedOps() -> [OpSpec] {
    [
        OpSpec(name: "add") { ctx, stream in
            add(ctx.binaryA, ctx.binaryB, stream: stream)
        },
        OpSpec(name: "subtract") { ctx, stream in
            subtract(ctx.binaryA, ctx.binaryB, stream: stream)
        },
        OpSpec(name: "multiply") { ctx, stream in
            multiply(ctx.binaryA, ctx.binaryB, stream: stream)
        },
        OpSpec(name: "divide") { ctx, stream in
            divide(ctx.binaryA, ctx.binaryB, stream: stream)
        },
        OpSpec(name: "matmul") { ctx, stream in
            matmul(ctx.matA, ctx.matB, stream: stream)
        },
        OpSpec(name: "softmax") { ctx, stream in
            softmax(ctx.unary, axis: -1, stream: stream)
        },
        OpSpec(name: "sigmoid") { ctx, stream in
            sigmoid(ctx.unary, stream: stream)
        },
        OpSpec(name: "astype_f16_to_f32") { ctx, stream in
            ctx.castInput.asType(.float32, stream: stream)
        },
        OpSpec(name: "reshape") { ctx, stream in
            reshaped(ctx.unary, ctx.reshapeTarget, stream: stream)
        },
        OpSpec(name: "expand_dims") { ctx, stream in
            expandedDimensions(ctx.unary, axis: 0, stream: stream)
        },
        OpSpec(name: "squeeze_axis0") { ctx, stream in
            squeezed(ctx.squeezeInput, axis: 0, stream: stream)
        },
        OpSpec(name: "transpose") { ctx, stream in
            transposed(ctx.unary, 1, 0, stream: stream)
        },
        OpSpec(name: "concatenate_axis0") { ctx, stream in
            concatenated([ctx.concatA, ctx.concatB], axis: 0, stream: stream)
        },
        OpSpec(name: "slice") { ctx, stream in
            ctx.sliceInput[ctx.sliceRowRange, ctx.sliceColRange, stream: stream]
        },
        OpSpec(name: "contiguous") { ctx, stream in
            contiguous(ctx.unary, stream: stream)
        },
    ]
}

func warmup(
    op: OpSpec, context: BenchContext, stream: StreamOrDevice, warmupIters: Int, syncEachIter: Bool
) {
    for _ in 0 ..< warmupIters {
        let y = op.run(context, stream)
        eval(y)
        if syncEachIter {
            stream.stream.synchronize()
        }
    }
    if !syncEachIter {
        stream.stream.synchronize()
    }
}

func precompile(op: OpSpec, context: BenchContext, stream: StreamOrDevice) {
    let y = op.run(context, stream)
    eval(y)
    stream.stream.synchronize()
}

func benchmark(
    op: OpSpec, context: BenchContext, stream: StreamOrDevice, iterations: Int, syncEachIter: Bool
) -> Double {
    var last = context.unary
    let start = DispatchTime.now().uptimeNanoseconds
    for _ in 0 ..< iterations {
        last = op.run(context, stream)
        eval(last)
        if syncEachIter {
            stream.stream.synchronize()
        }
    }
    if !syncEachIter {
        stream.stream.synchronize()
    }
    let end = DispatchTime.now().uptimeNanoseconds

    // Force the result to stay alive until after synchronization.
    _ = last.shape
    return Double(end - start) / 1_000_000.0 / Double(iterations)
}

func printDeviceHeader(name: String, stream: StreamOrDevice, cfg: BenchConfig) {
    print("")
    print("=== \(name) benchmark (\(stream)) ===")
    print(
        "warmup=\(cfg.warmup) iters=\(cfg.iterations) sync_each=\(cfg.syncEachIteration ? 1 : 0) shape=\(cfg.rows)x\(cfg.cols) matmul_k=\(cfg.matmulK)"
    )
}

func runDeviceBench(
    name: String, stream: StreamOrDevice, cfg: BenchConfig, ops: [OpSpec], useAneDiagnostics: Bool
) -> [String: Double] {
    printDeviceHeader(name: name, stream: stream, cfg: cfg)
    let ctx = makeContext(stream: stream, cfg: cfg)
    var result: [String: Double] = [:]

    print("precompiling \(ops.count) ops...")
    for op in ops {
        precompile(op: op, context: ctx, stream: stream)
    }

    for op in ops {
        warmup(op: op, context: ctx, stream: stream, warmupIters: cfg.warmup, syncEachIter: cfg.syncEachIteration)

        if useAneDiagnostics {
            ANE.resetDiagnostics()
        }

        let avgMs = benchmark(
            op: op, context: ctx, stream: stream, iterations: cfg.iterations, syncEachIter: cfg.syncEachIteration)
        result[op.name] = avgMs

        if useAneDiagnostics {
            let s = ANE.diagnostics()
            print(
                "\(leftPadded(op.name)) avg=\(String(format: "%.4f", avgMs))ms  ane_dispatches=\(s.aneDispatches)  cache_hits=\(s.compileCacheHits)  cache_misses=\(s.compileCacheMisses)  gpu_fallbacks=\(s.gpuFallbacks)"
            )
        } else {
            print("\(leftPadded(op.name)) avg=\(String(format: "%.4f", avgMs))ms")
        }
    }

    return result
}

func printComparison(_ gpu: [String: Double], _ ane: [String: Double], ops: [OpSpec]) {
    print("")
    print("=== ANE vs GPU (avg ms/op, lower is better) ===")
    for op in ops {
        guard let g = gpu[op.name], let a = ane[op.name] else { continue }
        let ratio = a / g
        print(
            "\(leftPadded(op.name)) gpu=\(String(format: "%.4f", g))  ane=\(String(format: "%.4f", a))  ane/gpu=\(String(format: "%.2f", ratio))x"
        )
    }
}

let cfg = BenchConfig.default
let ops = supportedOps()

print("MLX ANE runtime available: \(ANE.runtimeIsAvailable)")
if !ANE.runtimeIsAvailable {
    print("ANE runtime unavailable reason: \(ANE.runtimeUnavailableReason)")
}

guard Device.isAvailable(.gpu) else {
    print("GPU backend is unavailable.")
    fatalError("GPU backend is unavailable.")
}

var gpuResults: [String: Double] = [:]
var aneResults: [String: Double] = [:]

gpuResults = runDeviceBench(name: "GPU", stream: .gpu, cfg: cfg, ops: ops, useAneDiagnostics: false)

if Device.isAvailable(.ane) && ANE.runtimeIsAvailable {
    aneResults = runDeviceBench(name: "ANE", stream: .ane, cfg: cfg, ops: ops, useAneDiagnostics: true)
    printComparison(gpuResults, aneResults, ops: ops)
} else {
    print("Skipping ANE benchmark because ANE backend/runtime is unavailable.")
}
