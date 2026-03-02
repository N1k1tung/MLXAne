import Foundation

struct DualDevicePolicy: Sendable {
    let aneFraction: Double
    let splitAlign: Int
    let minOutputFeatures: Int
    let enabled: Bool

    init(
        aneFraction: Double = 0.33,
        splitAlign: Int = 64,
        minOutputFeatures: Int = 1024,
        enabled: Bool = true
    ) {
        self.aneFraction = aneFraction
        self.splitAlign = splitAlign
        self.minOutputFeatures = minOutputFeatures
        self.enabled = enabled
    }
}
