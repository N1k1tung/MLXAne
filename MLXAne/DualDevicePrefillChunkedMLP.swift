//
import Foundation
import MLX
import MLXLMCommon
import MLXNN

private func chunkAlignedDown(_ value: Int, align: Int) -> Int {
    guard align > 1 else { return value }
    return (value / align) * align
}

// Keep local to this file so it can live alongside the old MLP file.
private let chunkedCompiledSiluOnANE: @Sendable (MLXArray) -> MLXArray = {
    compile(shapeless: true) { x in
        multiply(x, sigmoid(x, stream: .ane), stream: .ane)
    }
}()

private let chunkedCompiledSiluOnGPU: @Sendable (MLXArray) -> MLXArray = {
    compile(shapeless: true) { x in
        multiply(x, sigmoid(x, stream: .gpu), stream: .gpu)
    }
}()

@inline(__always)
private func chunkedCompiledSilu(_ x: MLXArray, stream: StreamOrDevice) -> MLXArray {
    if stream == .gpu {
        return chunkedCompiledSiluOnGPU(x)
    }
    return chunkedCompiledSiluOnANE(x)
}

// TODO: move
let otherStream: StreamOrDevice = .ane

final class DualDevicePrefillChunkedMLP: Module, UnaryLayer {
    let inputFeatures: Int
    let hiddenFeatures: Int

    private let aneFraction: Double
    private let minPrefillTokens: Int
    private let tokenAlign: Int

    private let aneComputeDType: DType

    // GPU weights
    private let gateGPUWeightT: MLXArray
    private let upGPUWeightT: MLXArray
    private let downGPUWeightT: MLXArray
    private let gateGPUBias: MLXArray?
    private let upGPUBias: MLXArray?
    private let downGPUBias: MLXArray?

    // ANE weights
    private let gateANEWeightT: MLXArray
    private let upANEWeightT: MLXArray
    private let downANEWeightT: MLXArray
    private let gateANEBias: MLXArray?
    private let upANEBias: MLXArray?
    private let downANEBias: MLXArray?

    // Bound async queue growth a bit, same spirit as your current linear wrapper.
    private static let asyncCheckpointStride: UInt = 32
    private static let asyncCheckpointLock = UnfairLock()
    nonisolated(unsafe) private static var asyncCheckpointCounter = 0

    private static func chooseAneComputeDType(weightDType: DType) -> DType {
        switch weightDType {
        case .float16, .float32:
            return weightDType
        case .bfloat16:
            return .float32
        default:
            return .float16
        }
    }

    init?(
        gateLinear: Linear,
        upLinear: Linear,
        downLinear: Linear,
        policy: DualDevicePolicy
    ) {
        guard gateLinear.weight.ndim == 2,
              upLinear.weight.ndim == 2,
              downLinear.weight.ndim == 2
        else {
            return nil
        }

        let inputFeatures = gateLinear.weight.dim(1)
        let hiddenFeatures = gateLinear.weight.dim(0)

        guard hiddenFeatures == upLinear.weight.dim(0),
              inputFeatures == upLinear.weight.dim(1),
              downLinear.weight.dim(1) == hiddenFeatures,
              downLinear.weight.dim(0) == inputFeatures
        else {
            return nil
        }

        self.inputFeatures = inputFeatures
        self.hiddenFeatures = hiddenFeatures
        self.aneFraction = policy.aneFraction
        self.minPrefillTokens = max(2, policy.minPrefillTokens)
        self.tokenAlign = max(1, policy.splitAlign)


        let aneComputeDType = Self.chooseAneComputeDType(weightDType: gateLinear.weight.dtype)
        self.aneComputeDType = aneComputeDType

        // GPU copies
        self.gateGPUWeightT = contiguous(gateLinear.weight.transposed(stream: .gpu), stream: .gpu)
        self.upGPUWeightT = contiguous(upLinear.weight.transposed(stream: .gpu), stream: .gpu)
        self.downGPUWeightT = contiguous(downLinear.weight.transposed(stream: .gpu), stream: .gpu)

        self.gateGPUBias = gateLinear.bias.map { contiguous($0, stream: .gpu) }
        self.upGPUBias = upLinear.bias.map { contiguous($0, stream: .gpu) }
        self.downGPUBias = downLinear.bias.map { contiguous($0, stream: .gpu) }

        // ANE copies
        self.gateANEWeightT = contiguous(
            gateLinear.weight.asType(aneComputeDType, stream: otherStream).transposed(stream: otherStream),
            stream: otherStream
        )
        self.upANEWeightT = contiguous(
            upLinear.weight.asType(aneComputeDType, stream: otherStream).transposed(stream: otherStream),
            stream: otherStream
        )
        self.downANEWeightT = contiguous(
            downLinear.weight.asType(aneComputeDType, stream: otherStream).transposed(stream: otherStream),
            stream: otherStream
        )

        self.gateANEBias = gateLinear.bias.map {
            contiguous($0.asType(aneComputeDType, stream: otherStream), stream: otherStream)
        }
        self.upANEBias = upLinear.bias.map {
            contiguous($0.asType(aneComputeDType, stream: otherStream), stream: otherStream)
        }
        self.downANEBias = downLinear.bias.map {
            contiguous($0.asType(aneComputeDType, stream: otherStream), stream: otherStream)
        }

        eval(gateANEWeightT)
        eval(upANEWeightT)
        eval(downANEWeightT)
        _ = ANE.pinToSurface(gateANEWeightT)
        _ = ANE.pinToSurface(upANEWeightT)
        _ = ANE.pinToSurface(downANEWeightT)

        if let gateANEBias {
            eval(gateANEBias)
            _ = ANE.pinToSurface(gateANEBias)
        }
        if let upANEBias {
            eval(upANEBias)
            _ = ANE.pinToSurface(upANEBias)
        }
        if let downANEBias {
            eval(downANEBias)
            _ = ANE.pinToSurface(downANEBias)
        }

        super.init()
    }

    func callAsFunction(_ x: MLXArray) -> MLXArray {
        guard shouldUseChunkedPrefill(x),
              let split = chooseTokenSplit(x)
        else {
            return forwardWholeGPU(x)
        }

        guard let gpuX = sliceTokens(x, start: 0, end: split.gpuTokens, stream: .gpu),
              let aneX = sliceTokens(x, start: split.gpuTokens, end: split.totalTokens, stream: otherStream)
        else {
            return forwardWholeGPU(x)
        }

        let gpuOut = forwardChunk(
            gpuX,
            gateWeightT: gateGPUWeightT,
            gateBias: gateGPUBias,
            upWeightT: upGPUWeightT,
            upBias: upGPUBias,
            downWeightT: downGPUWeightT,
            downBias: downGPUBias,
            stream: .gpu,
            computeDType: nil
        )

        let aneOutRaw = forwardChunk(
            aneX,
            gateWeightT: gateANEWeightT,
            gateBias: gateANEBias,
            upWeightT: upANEWeightT,
            upBias: upANEBias,
            downWeightT: downANEWeightT,
            downBias: downANEBias,
            stream: otherStream,
            computeDType: aneComputeDType
        )

        let aneOut = moveToGPU(aneOutRaw, targetDType: gpuOut.dtype)
        let merged = concatenateTokenChunks(gpuOut: gpuOut, aneOut: aneOut, ndim: x.ndim)

        if shouldCheckpointMerge() {
            eval(merged)
        }
        return merged
    }

    private func shouldUseChunkedPrefill(_ x: MLXArray) -> Bool {
        guard x.dtype.isFloatingPoint else {
            return false
        }
        guard x.ndim == 2 || x.ndim == 3 else {
            return false
        }
        guard x.dim(-1) == inputFeatures else {
            return false
        }

        let tokens = x.dim(-2)
        guard tokens >= minPrefillTokens else {
            return false
        }

        return true
    }

    private func chooseTokenSplit(_ x: MLXArray) -> (gpuTokens: Int, aneTokens: Int, totalTokens: Int)? {
        let totalTokens = x.dim(-2)
        let align = max(tokenAlign, 1)

        guard totalTokens >= max(minPrefillTokens, align * 2) else {
            return nil
        }

        let targetAneTokens = Int(Double(totalTokens) * aneFraction)
        var aneTokens = chunkAlignedDown(targetAneTokens, align: align)
        if aneTokens < align {
            aneTokens = align
        }

        let maxAneTokens = chunkAlignedDown(totalTokens - align, align: align)
        if aneTokens > maxAneTokens {
            aneTokens = maxAneTokens
        }

        let gpuTokens = totalTokens - aneTokens
        guard gpuTokens >= align, aneTokens >= align else {
            return nil
        }
        guard gpuTokens % align == 0, aneTokens % align == 0 else {
            return nil
        }

        return (gpuTokens, aneTokens, totalTokens)
    }

    private func sliceTokens(
        _ x: MLXArray,
        start: Int,
        end: Int,
        stream: StreamOrDevice
    ) -> MLXArray? {
        guard start >= 0, end > start else {
            return nil
        }

        switch x.ndim {
        case 2:
            // [tokens, hidden]
            let sliced = x[start ..< end, 0..., stream: stream]
            return contiguous(sliced, stream: stream)

        case 3:
            // [batch, tokens, hidden]
            let sliced = x[0..., start ..< end, 0..., stream: stream]
            return contiguous(sliced, stream: stream)

        default:
            return nil
        }
    }

    private func concatenateTokenChunks(gpuOut: MLXArray, aneOut: MLXArray, ndim: Int) -> MLXArray {
        switch ndim {
        case 2:
            return concatenated([gpuOut, aneOut], axis: 0, stream: .gpu)
        case 3:
            return concatenated([gpuOut, aneOut], axis: 1, stream: .gpu)
        default:
            fatalError("Unsupported ndim \(ndim)")
        }
    }

    private func project(
        _ x: MLXArray,
        weightT: MLXArray,
        bias: MLXArray?,
        stream: StreamOrDevice,
        computeDType: DType?
    ) -> MLXArray {
        let xLocal: MLXArray
        if let computeDType {
            let typed = (x.dtype == computeDType) ? x : x.asType(computeDType, stream: stream)
            xLocal = contiguous(typed, stream: stream)
        } else {
            xLocal = contiguous(x, stream: stream)
        }

        var out = matmul(xLocal, weightT, stream: stream)
        if let bias {
            out = add(out, bias, stream: stream)
        }
        return out
    }

    private func forwardChunk(
        _ x: MLXArray,
        gateWeightT: MLXArray,
        gateBias: MLXArray?,
        upWeightT: MLXArray,
        upBias: MLXArray?,
        downWeightT: MLXArray,
        downBias: MLXArray?,
        stream: StreamOrDevice,
        computeDType: DType?
    ) -> MLXArray {
        let gateOut = project(
            x,
            weightT: gateWeightT,
            bias: gateBias,
            stream: stream,
            computeDType: computeDType
        )
        let upOut = project(
            x,
            weightT: upWeightT,
            bias: upBias,
            stream: stream,
            computeDType: computeDType
        )

        let activated = chunkedCompiledSilu(gateOut, stream: stream)
        let hidden = multiply(activated, upOut, stream: stream)

        return project(
            hidden,
            weightT: downWeightT,
            bias: downBias,
            stream: stream,
            computeDType: computeDType
        )
    }

    private func forwardWholeGPU(_ x: MLXArray) -> MLXArray {
        return forwardChunk(
            x,
            gateWeightT: gateGPUWeightT,
            gateBias: gateGPUBias,
            upWeightT: upGPUWeightT,
            upBias: upGPUBias,
            downWeightT: downGPUWeightT,
            downBias: downGPUBias,
            stream: .gpu,
            computeDType: nil
        )
    }

    private func moveToGPU(_ value: MLXArray, targetDType: DType) -> MLXArray {
        if value.dtype == targetDType {
            return contiguous(value, stream: .gpu)
        }
        return value.asType(targetDType, stream: .gpu)
    }

    private func shouldCheckpointMerge() -> Bool {
        return true
        return Self.asyncCheckpointLock.withLock {
            Self.asyncCheckpointCounter += 1
            if Self.asyncCheckpointCounter >= Self.asyncCheckpointStride {
                Self.asyncCheckpointCounter = 0
                return true
            }
            return false
        }
    }
}

private func buildDualDevicePrefillChunkedMLP(
    module: Module,
    keyComponents: [String],
    policy: DualDevicePolicy
) -> DualDevicePrefillChunkedMLP? {
    if !keyComponents.contains("layers") {
        return nil
    }
    if policy.restrictToMLP && !keyComponents.contains("mlp") {
        return nil
    }

    let childMap = Dictionary(uniqueKeysWithValues: module.children().flattened())
    guard let gate = selectChildLinear(
            children: childMap,
            preferred: ["gate_proj", "gate", "gateProj"]
          ),
          let up = selectChildLinear(
            children: childMap,
            preferred: ["up_proj", "up", "upProj"]
          ),
          let down = selectChildLinear(
            children: childMap,
            preferred: ["down_proj", "down", "downProj"]
          )
    else {
        return nil
    }

    return DualDevicePrefillChunkedMLP(
        gateLinear: gate,
        upLinear: up,
        downLinear: down,
        policy: policy
    )
}

// Replacement for the current rewriteModelForDualDevice.
// This version only swaps whole MLP blocks and does not wrap leaf Linear modules.
func rewriteModelForDualDeviceChunked(
    model: any LanguageModel,
    policy: DualDevicePolicy
) -> DualDeviceRewriteResult {
    var result = DualDeviceRewriteResult()
    var replacements = [(String, Module)]()

    for (key, module) in model.namedModules() {
        if key.isEmpty {
            continue
        }

        result.visited += 1
        let keyComponents = keyPathComponents(key)

        if let fusedMLP = buildDualDevicePrefillChunkedMLP(
            module: module,
            keyComponents: keyComponents,
            policy: policy
        ) {
            replacements.append((key, fusedMLP))
            result.wrapped += 1
            result.wrappedFusedMLP += 1
            continue
        }

        if !keyComponents.contains("layers") {
            result.skippedNonHidden += 1
        } else if policy.restrictToMLP && !keyComponents.contains("mlp") {
            result.skippedNonMLP += 1
        }
    }

    if !replacements.isEmpty {
        model.update(modules: ModuleChildren.unflattened(replacements))
    }

    return result
}

private func selectChildLinear(
    children: [String: Module],
    preferred: [String]
) -> Linear? {
    for key in preferred {
        if let linear = children[key] as? Linear, !(linear is QuantizedLinear) {
            return linear
        }
    }
    return nil
}

private func keyPathComponents(_ key: String) -> [String] {
    key.split(separator: ".").map(String.init)
}
