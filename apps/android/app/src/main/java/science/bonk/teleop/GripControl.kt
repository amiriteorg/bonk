package science.bonk.teleop

import kotlin.math.hypot
import kotlin.math.min

/** Touches on the pad -> clutch and gripper. Same behaviour as GripControl.swift.
 *
 *  Any touch holds the clutch. One thumb sliding down closes the gripper; two fingers pinching
 *  close it too. Every change of finger count re-anchors, so the gripper only ever moves
 *  because a finger did, and it stays where it was left when the pad is let go. */
class GripControl {
    var grip = 0f
        private set
    var touches = 0
        private set
    val clutch get() = touches > 0
    private var last = 0f

    /** [points] are x, y pairs in dp. */
    fun update(points: List<Pair<Float, Float>>) {
        val reading = when (points.size) {
            0 -> 0f
            1 -> points[0].second / SLIDE
            else -> -hypot(points[0].first - points[1].first, points[0].second - points[1].second) / PINCH
        }
        // Integrating steps means that pushing past either end does not have to be undone.
        if (touches > 0 && min(points.size, 2) == min(touches, 2)) grip = (grip + reading - last).coerceIn(0f, 1f)
        last = reading
        touches = points.size
    }

    companion object {
        const val SLIDE = 120f // dp from open to closed
        const val PINCH = 160f
    }
}
