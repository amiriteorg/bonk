package science.bonk.teleop

import java.nio.ByteBuffer
import org.json.JSONArray
import org.json.JSONObject
import org.junit.Assert.assertArrayEquals
import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertNull
import org.junit.Assert.assertTrue
import org.junit.Test

class WireTest {
    private val vectors = JSONObject(javaClass.getResource("/vectors.json")!!.readText())

    private fun objects(name: String) = vectors.getJSONArray(name).let { a -> List(a.length(), a::getJSONObject) }
    private fun hex(s: String) = s.chunked(2).map { it.toInt(16).toByte() }.toByteArray()
    private fun floats(a: JSONArray) = FloatArray(a.length()) { a.getDouble(it).toFloat() }

    @Test fun posePackets() {
        for (v in objects("pose")) {
            val packet = PosePacket(
                v.getLong("seq").toInt(), v.getDouble("t"), floats(v.getJSONArray("pos")), floats(v.getJSONArray("quat")),
                v.getDouble("grip").toFloat(), floats(v.getJSONArray("gyro")), v.getBoolean("clutch"), v.getBoolean("tracking"),
            )
            assertArrayEquals(hex(v.getString("hex")), packet.encode())
        }
    }

    @Test fun pairing() {
        val v = vectors.getJSONObject("pairing")
        val pairing = Pairing.parse(v.getString("uri"))!!
        assertEquals(v.getString("host"), pairing.host)
        assertArrayEquals(hex(v.getString("key_hex")), pairing.key)
        assertEquals(v.getString("uri"), pairing.toUri())
        for (bad in listOf("https://bonk.science", "", "bonkteleop://pair?v=2&h=a:1&k=AAAA", "bonkteleop://pair?v=1&h=a:1&k=AAAA")) {
            assertNull(Pairing.parse(bad))
        }
    }

    @Test fun signatures() {
        val v = vectors.getJSONObject("sign")
        val pairing = Pairing("", hex(v.getString("key_hex")))
        val (nonce, sdp, config) = listOf("nonce", "sdp", "config").map(v::getString)
        assertEquals(v.getString("offer_mac"), pairing.sign("offer", nonce, sdp))
        assertTrue(pairing.verify(v.getString("answer_mac"), "answer", nonce, sdp, config))
        assertFalse(pairing.verify(v.getString("answer_mac"), "answer", nonce, "$sdp ", config))
    }

    @Test fun timecodes() {
        for (v in objects("timecode")) {
            assertEquals(v.getString("bits"), Timecode.bits(v.getDouble("t")).joinToString("") { if (it) "1" else "0" })
        }
    }

    @Test fun rotationIsClockwiseAndHandlesStrides() {
        // 3x2 picture  1 2 3   turned clockwise   4 1
        //              4 5 6                      5 2
        //                                         6 3
        val planar = ByteBuffer.wrap(byteArrayOf(1, 2, 3, 0, 4, 5, 6, 0))
        val interleaved = ByteBuffer.wrap(byteArrayOf(1, 9, 2, 9, 3, 9, 0, 4, 9, 5, 9, 6, 9, 0))
        for ((src, row, pixel) in listOf(Triple(planar, 4, 1), Triple(interleaved, 7, 2))) {
            val out = ByteArray(12)
            rotatePlane(src, row, pixel, 3, 2, ByteBuffer.wrap(out), 4)
            assertArrayEquals(byteArrayOf(4, 1, 0, 0, 5, 2, 0, 0, 6, 3, 0, 0), out)
        }
    }
}

class GripTest {
    private fun grip(vararg steps: List<Pair<Float, Float>>) = GripControl().apply { steps.forEach { update(it, 0.0) } }
    private fun p(x: Int, y: Int) = x.toFloat() to y.toFloat()

    @Test fun slideDownCloses() {
        assertEquals(0.45f, grip(listOf(p(50, 20)), listOf(p(50, 80))).grip, 1e-5f)
        assertEquals(0.45f, grip(listOf(p(50, 20)), listOf(p(50, 80)), listOf(), listOf(p(0, 160))).grip, 1e-5f)
    }

    @Test fun pushingPastTheEndNeedsNoUndoing() =
        assertEquals(0.7f, grip(listOf(p(0, 0)), listOf(p(0, 500)), listOf(p(0, 440))).grip, 1e-5f)

    @Test fun pinchCloses() =
        assertEquals(0.7f, grip(listOf(p(0, 0), p(200, 0)), listOf(p(60, 0), p(140, 0))).grip, 1e-5f)

    @Test fun addingAFingerDoesNotMoveTheGripper() {
        val g = grip(listOf(p(50, 0)), listOf(p(50, 60)), listOf(p(50, 60), p(300, 20)), listOf(p(300, 20)))
        assertTrue(g.clutch)
        assertEquals(0.45f, g.grip, 1e-5f)
    }

    /** On a real phone the gripper opened from 0.89 to 0.63 in 5 s of carrying, and dropped the cube. */
    @Test fun aCreepingWobblyThumbKeepsItsGrip() {
        val g = grip(listOf(p(50, 100)), listOf(p(50, 300)))
        for (i in 1..600) {
            val t = i / 60.0
            g.update(listOf(50f to (300 - 8 * t + 4 * Math.sin(2 * Math.PI * 2 * t)).toFloat()), t)
        }
        assertEquals(1f, g.grip, 0f)
        g.update(listOf(p(50, 220 - 80)), 10.2) // a real slide up still opens it
        assertTrue(g.grip < 0.6f)
    }

    @Test fun theComputerCanOpenIt() {
        val g = grip(listOf(p(0, 0)), listOf(p(0, 200)))
        g.set(0f)
        g.update(listOf(p(0, 202)), 0.0)
        assertEquals(0f, g.grip, 0f)
        g.update(listOf(p(0, 266)), 0.0)
        assertEquals(0.5f, g.grip, 1e-5f)
    }
}
