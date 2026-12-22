package science.bonk.teleop

import kotlin.math.hypot
import kotlin.math.min

/** Touches on the pad -> clutch and gripper. Same behaviour as GripControl.swift.
 *
 *  Any touch holds the clutch. One thumb sliding down closes the gripper; two fingers pinching
 *  close it too. Every change of finger count re-anchors, so the gripper only ever moves
 *  because a finger did, and it stays where it was left when the pad is let go.
 *
 *  A thumb that holds the pad while the arm moves also wobbles and creeps, which must not drop
 *  what the gripper holds. So a finger has a resting place that creeps along with it, and the
 *  gripper moves only when the finger gets clearly away from there. */
class GripControl {
    var grip = 0f
        private set
    var touches = 0
        private set
    val clutch get() = touches > 0
    private var rest = 0f
    private var last = 0f
    private var lastTime = 0.0

    /** [points] are x, y pairs in dp; [time] is in seconds. */
    fun update(points: List<Pair<Float, Float>>, time: Double) {
        val reading = when (points.size) {
            0 -> 0f
            1 -> points[0].second / SLIDE
            else -> -hypot(points[0].first - points[1].first, points[0].second - points[1].second) / PINCH
        }
        if (touches > 0 && min(points.size, 2) == min(touches, 2)) {
            val most = CREEP * (time - lastTime).coerceAtLeast(0.0).toFloat()
            rest += (last - rest).coerceIn(-most, most)
            // Carrying the resting place along means that pushing past either end does not have to be undone.
            val pushed = rest.coerceIn(reading - CLOSING_PLAY, reading + OPENING_PLAY)
            grip = (grip + pushed - rest).coerceIn(0f, 1f)
            rest = pushed
        } else {
            rest = reading
        }
        last = reading
        lastTime = time
        touches = points.size
    }

    /** The computer moved the gripper, for example by resetting the scene. */
    fun set(value: Float) {
        grip = value.coerceIn(0f, 1f)
        rest = last
    }

    companion object {
        const val SLIDE = 120f // dp from open to closed
        const val PINCH = 160f
        // As fractions of a full slide:
        const val CLOSING_PLAY = 0.05f
        const val OPENING_PLAY = 0.15f
        const val CREEP = 0.125f // per second
    }
}
