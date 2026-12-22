package science.bonk.teleop

import java.net.URI
import java.net.URLDecoder
import java.nio.ByteBuffer
import java.nio.ByteOrder
import java.security.MessageDigest
import java.util.Base64
import javax.crypto.Mac
import javax.crypto.spec.SecretKeySpec

/** Wire format, version 1. The spec is protocol/PROTOCOL.md and the tests check this
 *  file against protocol/vectors.json, as the Python and Swift sides do. */
const val WIRE_VERSION = 1

/** World is right-handed, gravity aligned, +Y up. Device axes are for the phone in portrait:
 *  +X right, +Y to the top edge, +Z out of the screen. */
class PosePacket(
    val seq: Int,
    val time: Double,
    val position: FloatArray,
    val orientation: FloatArray, // xyzw
    val grip: Float,
    val gyro: FloatArray,
    val clutch: Boolean,
    val tracking: Boolean,
) {
    fun encode(): ByteArray = ByteBuffer.allocate(60).order(ByteOrder.LITTLE_ENDIAN).apply {
        put(WIRE_VERSION.toByte())
        put(((if (clutch) 1 else 0) or (if (tracking) 2 else 0)).toByte())
        putShort(0)
        putInt(seq)
        putDouble(time)
        position.forEach(::putFloat)
        orientation.forEach(::putFloat)
        putFloat(grip)
        gyro.forEach(::putFloat)
    }.array()
}

/** [host] is "address:port". */
class Pairing(val host: String, val key: ByteArray) {
    /** Covers the SDP and so the DTLS fingerprint: only a phone and a computer that share the
     *  QR code can complete a connection, although the exchange itself is plain HTTP. */
    fun sign(kind: String, nonce: String, vararg parts: String): String {
        val message = (listOf("bonk-teleop/$WIRE_VERSION $kind", nonce) + parts).joinToString("\n")
        val mac = Mac.getInstance("HmacSHA256").apply { init(SecretKeySpec(key, "HmacSHA256")) }
        return mac.doFinal(message.toByteArray()).joinToString("") { "%02x".format(it) }
    }

    fun verify(mac: String, kind: String, nonce: String, vararg parts: String) =
        MessageDigest.isEqual(mac.toByteArray(), sign(kind, nonce, *parts).toByteArray())

    fun toUri() = "bonkteleop://pair?v=$WIRE_VERSION&h=$host&k=" +
        Base64.getUrlEncoder().withoutPadding().encodeToString(key)

    companion object {
        fun parse(uri: String): Pairing? = runCatching {
            val parts = URI(uri.trim())
            val query = parts.rawQuery.split("&").associate {
                it.substringBefore("=") to URLDecoder.decode(it.substringAfter("=", ""), "UTF-8")
            }
            val key = Base64.getUrlDecoder().decode(query.getValue("k"))
            val host = query.getValue("h")
            require(parts.scheme == "bonkteleop" && query["v"] == "$WIRE_VERSION" && host.isNotEmpty() && key.size == 16)
            Pairing(host, key)
        }.getOrNull()
    }
}

/** Capture time burned into a strip under each camera frame, because WebRTC does not carry it. */
object Timecode {
    const val WIDTH = 480
    const val HEIGHT = 640
    const val STRIP = 16
    const val CELLS = 30

    fun bits(time: Double): BooleanArray {
        val ms = (Math.floor(time * 1000 + 0.5).toLong() and 0xFFFFF).toInt()
        var crc = 0
        for (shift in intArrayOf(16, 8, 0)) {
            crc = crc xor (ms shr shift and 0xFF)
            repeat(8) { crc = (if (crc and 0x80 != 0) (crc shl 1) xor 0x07 else crc shl 1) and 0xFF }
        }
        val word = (0b10 shl 28) or (ms shl 8) or crc
        return BooleanArray(CELLS) { word shr (CELLS - 1 - it) and 1 == 1 }
    }
}
