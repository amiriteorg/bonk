package science.bonk.teleop

import android.content.Context
import android.hardware.Sensor
import android.hardware.SensorEvent
import android.hardware.SensorEventListener
import android.hardware.SensorManager
import android.opengl.GLES11Ext
import android.opengl.GLES20
import android.os.Build
import android.os.SystemClock
import android.util.Log
import com.google.ar.core.CameraConfig
import com.google.ar.core.CameraConfigFilter
import com.google.ar.core.Config
import com.google.ar.core.Frame
import com.google.ar.core.Session
import com.google.ar.core.TrackingFailureReason
import com.google.ar.core.TrackingState
import com.google.ar.core.exceptions.NotYetAvailableException
import java.util.EnumSet
import kotlin.concurrent.thread
import org.webrtc.EglBase
import org.webrtc.JavaI420Buffer
import org.webrtc.VideoFrame

/** ARCore's visual-inertial pose, at the camera's frame rate. ARCore already fuses the camera
 *  with the IMU; the raw gyro is sent along for the dataset. */
class PoseSource(private val context: Context) : SensorEventListener {
    // Written by the touch pad, read at frame rate.
    @Volatile var clutch = false
    @Volatile var grip = 0f

    /** Emulator only: stands in for moving the phone. */
    @Volatile var simulated = floatArrayOf(0f, 0f, 0f)

    /** All three are called on the tracking thread. */
    @Volatile var onPose: ((PosePacket) -> Unit)? = null
    @Volatile var onCamera: ((VideoFrame) -> Unit)? = null
    @Volatile var onTracking: ((good: Boolean, hint: String) -> Unit)? = null

    @Volatile private var running: Thread? = null
    @Volatile private var gyro = FloatArray(3)
    private val sensors = context.getSystemService(SensorManager::class.java)
    private var seq = 0
    private var tracking: Pair<Boolean, String>? = null

    fun start() {
        if (running != null) return
        sensors.getDefaultSensor(Sensor.TYPE_GYROSCOPE)?.let {
            sensors.registerListener(this, it, SensorManager.SENSOR_DELAY_GAME)
        }
        tracking = null
        running = thread(name = "bonk-pose", priority = Thread.MAX_PRIORITY) {
            try {
                if (EMULATOR) simulate() else track()
            } catch (e: Exception) {
                Log.e("BonkTeleop", "tracking stopped", e)
                report(false, "Tracking stopped. Reopen the app")
            }
        }
    }

    fun stop() {
        sensors.unregisterListener(this)
        val thread = running
        running = null
        thread?.join(1000)
    }

    private fun track() {
        // ARCore delivers camera frames through a GL texture, so it needs a context to do it in.
        val egl = EglBase.create()
        egl.createDummyPbufferSurface()
        egl.makeCurrent()
        val texture = IntArray(1)
        GLES20.glGenTextures(1, texture, 0)
        GLES20.glBindTexture(GLES11Ext.GL_TEXTURE_EXTERNAL_OES, texture[0])
        val session = Session(context)
        try {
            val fast = CameraConfigFilter(session).setTargetFps(EnumSet.of(CameraConfig.TargetFps.TARGET_FPS_60))
            session.getSupportedCameraConfigs(fast).firstOrNull()?.let { session.cameraConfig = it }
            session.configure(
                Config(session).apply {
                    updateMode = Config.UpdateMode.BLOCKING
                    planeFindingMode = Config.PlaneFindingMode.DISABLED
                    lightEstimationMode = Config.LightEstimationMode.DISABLED
                    focusMode = Config.FocusMode.AUTO
                },
            )
            session.setCameraTextureName(texture[0])
            session.resume()
            var lastFrame = 0L
            var lastCamera = 0.0
            while (running === Thread.currentThread()) {
                val frame = session.update()
                if (frame.timestamp == lastFrame) continue
                lastFrame = frame.timestamp
                val good = frame.camera.trackingState == TrackingState.TRACKING
                report(good, if (good) "" else hint(frame.camera.trackingFailureReason))
                val time = captureTime(frame.timestamp)
                val pose = frame.androidSensorPose // already in the portrait device axes the wire uses
                send(time, pose.translation, pose.rotationQuaternion, good)
                if (onCamera != null && time - lastCamera > 0.030) {
                    lastCamera = time
                    camera(frame, time)
                }
            }
        } finally {
            session.close()
            egl.release()
        }
    }

    private fun hint(reason: TrackingFailureReason) = when (reason) {
        TrackingFailureReason.EXCESSIVE_MOTION -> "Move slower"
        TrackingFailureReason.INSUFFICIENT_LIGHT -> "Too dark to track"
        TrackingFailureReason.INSUFFICIENT_FEATURES -> "Point the camera at more detail"
        TrackingFailureReason.CAMERA_UNAVAILABLE -> "Another app is using the camera"
        else -> "Finding its place. Move the phone a little"
    }

    /** ARCore does not say which clock a camera's timestamps use, and phones differ. The right
     *  one is whichever makes the frame a plausible few milliseconds old. */
    private fun captureTime(timestamp: Long): Double {
        val now = System.nanoTime()
        val age = longArrayOf(SystemClock.elapsedRealtimeNanos() - timestamp, now - timestamp)
            .filter { it in 0..500_000_000L }.minOrNull() ?: 0L
        return (now - age) / 1e9
    }

    private fun camera(frame: Frame, time: Double) {
        val image = try {
            frame.acquireCameraImage()
        } catch (_: NotYetAvailableException) {
            return
        }
        image.use {
            if (it.width != Timecode.HEIGHT || it.height != Timecode.WIDTH) return // ARCore's CPU image is 640x480
            val out = JavaI420Buffer.allocate(Timecode.WIDTH, Timecode.HEIGHT + Timecode.STRIP)
            val (y, u, v) = it.planes
            rotatePlane(y.buffer, y.rowStride, y.pixelStride, it.width, it.height, out.dataY, out.strideY)
            for ((plane, dst, stride) in listOf(Triple(u, out.dataU, out.strideU), Triple(v, out.dataV, out.strideV))) {
                rotatePlane(plane.buffer, plane.rowStride, plane.pixelStride, it.width / 2, it.height / 2, dst, stride)
                for (i in Timecode.HEIGHT / 2 * stride until (Timecode.HEIGHT + Timecode.STRIP) / 2 * stride) dst.put(i, 128.toByte())
            }
            drawTimecode(out.dataY, out.strideY, time)
            val video = VideoFrame(out, 0, (time * 1e9).toLong())
            onCamera?.invoke(video)
            video.release()
        }
    }

    private fun send(time: Double, position: FloatArray, orientation: FloatArray, good: Boolean) {
        onPose?.invoke(PosePacket(++seq, time, position, orientation, grip, gyro, clutch, good))
    }

    private fun report(good: Boolean, hint: String) {
        if (tracking != good to hint) {
            tracking = good to hint
            onTracking?.invoke(good, hint)
        }
    }

    private fun simulate() {
        report(true, "")
        while (running === Thread.currentThread()) {
            send(now(), simulated, floatArrayOf(0f, 0f, 0f, 1f), true)
            Thread.sleep(16)
        }
    }

    override fun onSensorChanged(event: SensorEvent) { gyro = event.values.copyOf(3) }
    override fun onAccuracyChanged(sensor: Sensor?, accuracy: Int) = Unit

    companion object {
        val EMULATOR = Build.HARDWARE in setOf("ranchu", "goldfish")
        fun now() = System.nanoTime() / 1e9
    }
}
