import Foundation
import MLX
import MLXNN

final class DualDeviceLinear: Linear {
    let inputFeatures: Int
    let outputFeatures: Int
    let gpuRows: Int
    let aneRows: Int

    private let gpuWeightT: MLXArray
    private let gpuBias: MLXArray?

    private let aneWeightTFp16: MLXArray
    private let aneBiasFp16: MLXArray?
    private static let synchronizeBranchesBeforeMerge: Bool = true

    private func shouldUseDualPath(_ x: MLXArray) -> Bool {
        guard x.ndim >= 1, x.dim(-1) == inputFeatures, x.dtype.isFloatingPoint else {
            return false
        }

        // Decode path uses single-token activations and is currently more
        // stable on the baseline path. Keep dual split for prefill.
        if x.ndim == 1 {
            return false
        }
        if x.dim(-2) <= 1 {
            return false
        }

        return true
    }

    init?(linear: Linear, gpuRows: Int, aneRows: Int) {
        guard linear.weight.ndim == 2 else {
            return nil
        }

        let outputFeatures = linear.weight.dim(0)
        let inputFeatures = linear.weight.dim(1)

        guard outputFeatures > 0, inputFeatures > 0 else {
            return nil
        }

        guard gpuRows > 0, aneRows > 0, gpuRows + aneRows == outputFeatures else {
            return nil
        }

        self.inputFeatures = inputFeatures
        self.outputFeatures = outputFeatures
        self.gpuRows = gpuRows
        self.aneRows = aneRows

        let gpuWeight = linear.weight[0 ..< gpuRows, 0 ..< inputFeatures, stream: .gpu]
        let aneWeight = linear.weight[gpuRows ..< outputFeatures, 0 ..< inputFeatures, stream: .ane]
            .asType(.float16, stream: .ane)

        self.gpuWeightT = contiguous(gpuWeight.transposed(stream: .gpu), stream: .gpu)
        self.aneWeightTFp16 = contiguous(
            aneWeight.transposed(stream: .ane),
            stream: .ane
        )

        if let bias = linear.bias {
            self.gpuBias = contiguous(bias[0 ..< gpuRows, stream: .gpu], stream: .gpu)
            self.aneBiasFp16 = contiguous(
                bias[gpuRows ..< outputFeatures, stream: .ane].asType(.float16, stream: .ane),
                stream: .ane
            )
        } else {
            self.gpuBias = nil
            self.aneBiasFp16 = nil
        }

        super.init(weight: linear.weight, bias: linear.bias)
    }

    override func callAsFunction(_ x: MLXArray) -> MLXArray {
        guard shouldUseDualPath(x) else {
            return super.callAsFunction(x)
        }

        let gpuMatmul = matmul(x, gpuWeightT, stream: .gpu)
        let gpuOut: MLXArray
        if let gpuBias {
            gpuOut = add(gpuMatmul, gpuBias, stream: .gpu)
        } else {
            gpuOut = gpuMatmul
        }

        let xAneFp16 = contiguous(x.asType(.float16, stream: .ane), stream: .ane)
        let aneMatmul = matmul(xAneFp16, aneWeightTFp16, stream: .ane)
        let aneOutFp16: MLXArray
        if let aneBiasFp16 {
            aneOutFp16 = add(aneMatmul, aneBiasFp16, stream: .ane)
        } else {
            aneOutFp16 = aneMatmul
        }

        if Self.synchronizeBranchesBeforeMerge {
            eval(gpuOut, aneOutFp16)
        }

        let aneOut = aneOutFp16.asType(gpuOut.dtype, stream: .gpu)
        return concatenated([gpuOut, aneOut], axis: -1, stream: .gpu)
    }
}
