package science.bonk.teleop

import android.app.Application
import android.content.Context
import android.os.Handler
import android.os.Looper
import android.os.SystemClock
import android.os.VibrationEffect
import android.os.Vibrator
import android.util.Log
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.setValue
import androidx.lifecycle.AndroidViewModel
import java.util.concurrent.Executors
import org.json.JSONObject
import org.webrtc.VideoTrack

enum class Phase { UNPAIRED, CONNECTING, CONNECTED }

data class HostState(
    val task: String = "",
    val canRecord: Boolean = false,
    val recording: Boolean = false,
    val seconds: Int = 0,
    val episodes: Int = 0,
    val active: Boolean = false,
    val note: String = "",
)

/** Everything the screens show, and the glue between tracking and the connection. */
class Teleop(app: Application) : AndroidViewModel(app), Link.Events {
    var phase by mutableStateOf(Phase.UNPAIRED); private set
    var host by mutableStateOf(HostState()); private set
    var hostName by mutableStateOf(""); private set
    var sendsCamera by mutableStateOf(false); private set
    var trackingHint by mutableStateOf(""); private set
    var view by mutableStateOf<VideoTrack?>(null); private set
    var held by mutableStateOf(false); private set
    var grip by mutableStateOf(0f); private set
    var problem by mutableStateOf<String?>(null)

    val poses = PoseSource(app)
    private val control = GripControl()
    private val main = Handler(Looper.getMainLooper())
    private val network = Executors.newSingleThreadExecutor()
    private val vibrator = app.getSystemService(Vibrator::class.java)
    private val store = app.getSharedPreferences("pairing", Context.MODE_PRIVATE)
    @Volatile private var pairing: Pairing? = null
    private var visible = false

    /** The link in use. Events from any other are from one that has been replaced. */
    @Volatile private var link: Link? = null

    init {
        poses.onTracking = { good, hint -> main.post { trackingHint = if (good) "" else hint } }
        store.getString("uri", null)?.let(Pairing::parse)?.let(::pair)
    }

    fun open(uri: String) {
        val new = Pairing.parse(uri)
        if (new == null) problem = "That isn't a Bonk Teleop code. Scan the one on your computer." else pair(new)
    }

    private fun pair(new: Pairing) {
        problem = null
        pairing = new
        connect()
    }

    fun unpair() {
        pairing = null
        phase = Phase.UNPAIRED
        store.edit().clear().apply()
        poses.onPose = null
        poses.onCamera = null
        poses.stop()
        drop()
    }

    fun press(button: String) {
        buzz(VibrationEffect.EFFECT_TICK)
        link?.press(JSONObject(mapOf("t" to button)))
    }

    fun touch(points: List<Pair<Float, Float>>) {
        val was = control.clutch
        control.update(points, SystemClock.elapsedRealtimeNanos() / 1e9)
        poses.grip = control.grip
        poses.clutch = control.clutch
        held = control.clutch
        grip = control.grip
        if (was != held) buzz(VibrationEffect.EFFECT_TICK)
    }

    /** ARCore must not hold the camera while the app is hidden, and nor should the clutch. */
    fun shown(now: Boolean) {
        visible = now
        if (!now) {
            touch(emptyList())
            poses.stop()
        } else if (phase == Phase.CONNECTED) {
            poses.start()
        }
    }

    private fun drop() {
        val old = link
        link = null
        view = null
        if (old != null) network.execute(old::close)
    }

    private fun connect() {
        val target = pairing ?: return
        poses.onPose = null
        poses.onCamera = null
        drop()
        phase = Phase.CONNECTING
        network.execute { attempt(target) }
    }

    private fun attempt(target: Pairing) {
        if (target !== pairing) return
        val new = Link(getApplication(), target, this)
        link = new
        try {
            new.connect()
            store.edit().putString("uri", target.toUri()).apply()
        } catch (e: Exception) {
            Log.i("BonkTeleop", "connect: $e")
            link = null
            new.close()
            main.post {
                if (target !== pairing) return@post
                if (e is Refused) {
                    unpair()
                    problem = e.message
                } else {
                    problem = "Can't reach the computer. Check that both are on the same Wi-Fi."
                    main.postDelayed({ if (target === pairing && phase == Phase.CONNECTING) connect() }, 1500)
                }
            }
        }
    }

    override fun connected(link: Link) {
        main.post {
            if (link !== this.link) return@post
            phase = Phase.CONNECTED
            problem = null
            hostName = link.hostName
            sendsCamera = link.wantsCamera
            view = link.view
            poses.onPose = link::send
            poses.onCamera = if (link.wantsCamera) link::push else null
            if (visible) poses.start()
        }
    }

    override fun lost(link: Link) {
        main.post { if (link === this.link) connect() }
    }

    override fun message(link: Link, message: JSONObject) {
        main.post {
            if (link !== this.link) return@post
            when (message.optString("t")) {
                "state" -> host = HostState(
                    message.optString("task"), message.optBoolean("can_record"), message.optBoolean("recording"),
                    message.optInt("seconds"), message.optInt("episodes"), message.optBoolean("active"),
                    message.optString("note"),
                )
                "grip" -> if (message.has("value")) {
                    control.set(message.optDouble("value", 0.0).toFloat())
                    poses.grip = control.grip
                    grip = control.grip
                }
                "haptic" -> buzz(
                    if (message.optString("kind") == "success") VibrationEffect.EFFECT_DOUBLE_CLICK
                    else VibrationEffect.EFFECT_CLICK,
                )
            }
        }
    }

    private fun buzz(effect: Int) {
        if (android.os.Build.VERSION.SDK_INT >= 29) vibrator.vibrate(VibrationEffect.createPredefined(effect))
        else vibrator.vibrate(VibrationEffect.createOneShot(12, VibrationEffect.DEFAULT_AMPLITUDE))
    }

    override fun onCleared() {
        pairing = null
        poses.stop()
        drop()
        network.shutdown()
    }
}
