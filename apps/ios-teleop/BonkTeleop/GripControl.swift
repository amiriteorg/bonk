import CoreGraphics

/// Touches on the pad -> clutch and gripper.
///
/// Any touch holds the clutch. One thumb sliding down closes the gripper; two fingers
/// pinching close it too. Every change of finger count re-anchors, so the gripper only
/// ever moves because a finger did, and it stays where it was left when the pad is let go.
struct GripControl {
    static let slide: CGFloat = 120  // points from open to closed
    static let pinch: CGFloat = 160

    private(set) var grip: CGFloat = 0
    private(set) var touches = 0
    private var last: CGFloat = 0
    var clutch: Bool { touches > 0 }

    mutating func update(_ points: [CGPoint]) {
        let reading: CGFloat
        switch points.count {
        case 0: reading = 0
        case 1: reading = points[0].y / Self.slide
        default: reading = -hypot(points[0].x - points[1].x, points[0].y - points[1].y) / Self.pinch
        }
        // Integrating steps means that pushing past either end does not have to be undone.
        if min(points.count, 2) == min(touches, 2), touches > 0 {
            grip = min(max(grip + reading - last, 0), 1)
        }
        last = reading
        touches = points.count
    }
}
