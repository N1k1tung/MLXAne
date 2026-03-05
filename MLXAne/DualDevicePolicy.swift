import Foundation

struct DualDevicePolicy: Sendable {
    let aneFraction: Double
    let splitAlign: Int
    let minOutputFeatures: Int
    let minPrefillTokens: Int
    let restrictToMLP: Bool
    let synchronizeBranchesBeforeMerge: Bool

    private static func envDouble(_ key: String, fallback: Double) -> Double {
        guard let raw = ProcessInfo.processInfo.environment[key], let value = Double(raw) else {
            return fallback
        }
        return value
    }

    private static func envInt(_ key: String, fallback: Int) -> Int {
        guard let raw = ProcessInfo.processInfo.environment[key], let value = Int(raw) else {
            return fallback
        }
        return value
    }

    private static func envBool(_ key: String, fallback: Bool) -> Bool {
        guard let raw = ProcessInfo.processInfo.environment[key] else {
            return fallback
        }
        return raw != "0"
    }

    init(
        aneFraction: Double = DualDevicePolicy.envDouble("MLX_DUAL_ANE_FRACTION", fallback: 0.25),
        splitAlign: Int = DualDevicePolicy.envInt("MLX_DUAL_SPLIT_ALIGN", fallback: 128),
        minOutputFeatures: Int = DualDevicePolicy.envInt("MLX_DUAL_MIN_OUT_FEATURES", fallback: 2048),
        minPrefillTokens: Int = DualDevicePolicy.envInt("MLX_DUAL_MIN_PREFILL_TOKENS", fallback: 64),
        restrictToMLP: Bool = DualDevicePolicy.envBool("MLX_DUAL_RESTRICT_MLP", fallback: true),
        synchronizeBranchesBeforeMerge: Bool = DualDevicePolicy.envBool("MLX_DUAL_SYNC_BRANCHES", fallback: false),
    ) {
        self.aneFraction = aneFraction
        self.splitAlign = splitAlign
        self.minOutputFeatures = minOutputFeatures
        self.minPrefillTokens = minPrefillTokens
        self.restrictToMLP = restrictToMLP
        self.synchronizeBranchesBeforeMerge = synchronizeBranchesBeforeMerge
    }
}
