package science.bonk.teleop

import java.nio.ByteBuffer

/** Rotates one camera plane a quarter turn clockwise, so a landscape sensor image comes out
 *  upright in portrait. [w] and [h] are the source size. */
fun rotatePlane(src: ByteBuffer, rowStride: Int, pixelStride: Int, w: Int, h: Int, dst: ByteBuffer, dstStride: Int) {
    val row = ByteArray(w)
    for (y in 0 until h) {
        val start = y * rowStride
        if (pixelStride == 1) {
            src.position(start)
            src.get(row, 0, w)
        } else {
            for (x in 0 until w) row[x] = src.get(start + x * pixelStride)
        }
        val column = h - 1 - y
        for (x in 0 until w) dst.put(x * dstStride + column, row[x])
    }
}

/** Fills the strip under the picture with [time]; chroma is left neutral. */
fun drawTimecode(luma: ByteBuffer, stride: Int, time: Double) {
    val cell = Timecode.WIDTH / Timecode.CELLS
    val line = ByteArray(Timecode.WIDTH)
    Timecode.bits(time).forEachIndexed { i, bit -> line.fill((if (bit) 235 else 16).toByte(), i * cell, (i + 1) * cell) }
    for (y in Timecode.HEIGHT until Timecode.HEIGHT + Timecode.STRIP) {
        luma.position(y * stride)
        luma.put(line)
    }
    luma.position(0)
}
