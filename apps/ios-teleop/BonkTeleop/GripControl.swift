import CoreGraphics

/// Touches on the pad -> clutch and gripper.
///
/// Any touch holds the clutch. One thumb sliding down closes the gripper; two fingers
/// pinching close it too. Every change of finger count re-anchors, so the gripper only
/// ever moves because a finger did, and it stays where it was left when the pad is let go.
///
/// A thumb that holds the pad while the arm moves also wobbles and creeps, which must not
/// drop what the gripper holds. So a finger has a resting place that creeps along with it,
/// and the gripper moves only when the finger gets clearly away from there.
struct GripControl {
    static let slide: CGFloat = 120  // points from open to closed
    static let pinch: CGFloat = 160
    // As fractions of a full slide:
    static let closingPlay: CGFloat = 0.05
    static let openingPlay: CGFloat = 0.15
    static let creep: CGFloat = 0.125  // per second

    private(set) var grip: CGFloat = 0
    private(set) var touches = 0
    private var rest: CGFloat = 0
    private var last: CGFloat = 0
    private var lastTime = 0.0
    var clutch: Bool { touches > 0 }

    mutating func update(_ points: [CGPoint], at time: Double) {
        let reading: CGFloat
        switch points.count {
        case 0: reading = 0
        case 1: reading = points[0].y / Self.slide
        default: reading = -hypot(points[0].x - points[1].x, points[0].y - points[1].y) / Self.pinch
        }
        if min(points.count, 2) == min(touches, 2), touches > 0 {
            let most = Self.creep * max(time - lastTime, 0)
            rest += min(max(last - rest, -most), most)
            // Carrying the resting place along means that pushing past either end does not have to be undone.
            let pushed = min(max(rest, reading - Self.closingPlay), reading + Self.openingPlay)
            grip = min(max(grip + pushed - rest, 0), 1)
            rest = pushed
        } else {
            rest = reading
        }
        (last, lastTime) = (reading, time)
        touches = points.count
    }

    /// The computer moved the gripper, for example by resetting the scene.
    mutating func set(_ value: CGFloat) {
        grip = min(max(value, 0), 1)
        rest = last
    }
}
