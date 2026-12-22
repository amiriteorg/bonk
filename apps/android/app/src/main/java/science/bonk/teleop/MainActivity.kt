package science.bonk.teleop

import android.Manifest
import android.annotation.SuppressLint
import android.content.Context
import android.content.Intent
import android.content.pm.PackageManager
import android.net.Uri
import android.os.Bundle
import android.provider.Settings
import android.view.MotionEvent
import android.view.View
import android.view.WindowManager
import androidx.activity.ComponentActivity
import androidx.activity.compose.setContent
import androidx.activity.enableEdgeToEdge
import androidx.activity.result.contract.ActivityResultContracts
import androidx.activity.viewModels
import androidx.compose.foundation.background
import androidx.compose.foundation.gestures.detectDragGestures
import androidx.compose.foundation.layout.*
import androidx.compose.foundation.shape.CircleShape
import androidx.compose.foundation.shape.RoundedCornerShape
import androidx.compose.material3.*
import androidx.compose.runtime.*
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.draw.alpha
import androidx.compose.ui.draw.clip
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.input.pointer.pointerInput
import androidx.compose.ui.semantics.contentDescription
import androidx.compose.ui.semantics.semantics
import androidx.compose.ui.text.font.FontWeight
import androidx.compose.ui.text.style.TextAlign
import androidx.compose.ui.text.style.TextOverflow
import androidx.compose.ui.unit.dp
import androidx.compose.ui.unit.sp
import androidx.compose.ui.viewinterop.AndroidView
import com.google.ar.core.ArCoreApk
import com.google.ar.core.exceptions.UnavailableException
import com.google.mlkit.vision.barcode.common.Barcode
import com.google.mlkit.vision.codescanner.GmsBarcodeScannerOptions
import com.google.mlkit.vision.codescanner.GmsBarcodeScanning
import org.webrtc.RendererCommon
import org.webrtc.SurfaceViewRenderer
import org.webrtc.VideoTrack

private val Background = Color(0xFF0E0F13)
private val Panel = Color(0xFF1C1E25)
private val Ink = Color(0xFFE8E9EE)
private val Dim = Color(0xFF9A9EAB)
private val Accent = Color(0xFFFFBD2E)
private val OnAccent = Color(0xFF1B1300)
private val Ok = Color(0xFF5AD19A)
private val Warn = Color(0xFFFF7A59)

class MainActivity : ComponentActivity() {
    private val teleop: Teleop by viewModels()
    private var askedForArCore = false
    private var blocked by mutableStateOf<String?>(null) // why the phone cannot track
    private val permission = registerForActivityResult(ActivityResultContracts.RequestPermission()) { prepare() }

    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)
        enableEdgeToEdge()
        window.addFlags(WindowManager.LayoutParams.FLAG_KEEP_SCREEN_ON)
        if (savedInstanceState == null) {
            intent.dataString?.let(teleop::open)
            if (!hasCamera()) permission.launch(Manifest.permission.CAMERA)
        }
        setContent {
            MaterialTheme(darkColorScheme(primary = Accent, onPrimary = OnAccent, background = Background, surface = Panel)) {
                Surface(Modifier.fillMaxSize(), color = Background, contentColor = Ink) {
                    Box(Modifier.safeDrawingPadding()) {
                        if (teleop.phase == Phase.UNPAIRED || blocked != null) PairScreen(teleop, blocked, ::scan, ::openSettings)
                        else DriveScreen(teleop)
                    }
                }
            }
        }
    }

    override fun onNewIntent(intent: Intent) {
        super.onNewIntent(intent)
        intent.dataString?.let(teleop::open)
    }

    override fun onResume() {
        super.onResume()
        prepare()
    }

    override fun onPause() {
        super.onPause()
        teleop.shown(false)
    }

    private fun hasCamera() = checkSelfPermission(Manifest.permission.CAMERA) == PackageManager.PERMISSION_GRANTED

    /** Tracking needs the camera permission and Google Play Services for AR. */
    private fun prepare() {
        blocked = when {
            PoseSource.EMULATOR -> null
            !hasCamera() -> "Bonk Teleop needs the camera to track how you move the phone."
            else -> try {
                when (ArCoreApk.getInstance().requestInstall(this, !askedForArCore)) {
                    ArCoreApk.InstallStatus.INSTALLED -> null
                    else -> { askedForArCore = true; "Installing Google Play Services for AR" }
                }
            } catch (_: UnavailableException) {
                "This phone can't track its position: it needs Google Play Services for AR."
            }
        }
        teleop.shown(blocked == null)
    }

    private fun openSettings() =
        startActivity(Intent(Settings.ACTION_APPLICATION_DETAILS_SETTINGS, Uri.fromParts("package", packageName, null)))

    private fun scan() {
        val qr = GmsBarcodeScannerOptions.Builder().setBarcodeFormats(Barcode.FORMAT_QR_CODE).build()
        GmsBarcodeScanning.getClient(this, qr).startScan()
            .addOnSuccessListener { it.rawValue?.let(teleop::open) }
            .addOnFailureListener { teleop.problem = "The scanner didn't open. Point the phone's camera app at the code instead." }
    }
}

@Composable
private fun PairScreen(teleop: Teleop, blocked: String?, scan: () -> Unit, settings: () -> Unit) {
    Column(Modifier.fillMaxSize().padding(24.dp)) {
        Text("Scan the code on your computer", fontSize = 32.sp, lineHeight = 38.sp, fontWeight = FontWeight.Bold)
        Text("Run bonk-teleop sim there. Phone and computer need the same Wi-Fi.", Modifier.padding(top = 8.dp), color = Dim)
        Spacer(Modifier.weight(1f))
        (blocked ?: teleop.problem)?.let { Text(it, Modifier.padding(bottom = 16.dp), color = Warn) }
        if (blocked != null) BonkButton("Open settings", true, Modifier.fillMaxWidth(), settings)
        else BonkButton("Scan code", true, Modifier.fillMaxWidth(), scan)
    }
}

@Composable
private fun DriveScreen(teleop: Teleop) {
    val connected = teleop.phase == Phase.CONNECTED
    Column(Modifier.fillMaxSize().padding(horizontal = 12.dp), verticalArrangement = Arrangement.spacedBy(12.dp)) {
        Header(teleop)
        Box(Modifier.weight(1f).fillMaxWidth(), Alignment.Center) {
            Box(Modifier.aspectRatio(2f / 3f, matchHeightConstraintsFirst = true).then(emulatorDrag(teleop)), Alignment.Center) {
                teleop.view?.let { RobotView(it) }
                if (!connected) {
                    Column(horizontalAlignment = Alignment.CenterHorizontally, verticalArrangement = Arrangement.spacedBy(12.dp)) {
                        CircularProgressIndicator(color = Dim)
                        Text(teleop.problem ?: "Connecting", color = Dim, textAlign = TextAlign.Center)
                    }
                }
            }
        }
        if (connected) Buttons(teleop)
        HoldPad(teleop, connected)
    }
}

@Composable
private fun Header(teleop: Teleop) {
    val (text, color) = when {
        teleop.phase == Phase.CONNECTING -> "Connecting" to Warn
        teleop.trackingHint.isNotEmpty() -> teleop.trackingHint to Warn
        teleop.host.note.isNotEmpty() -> teleop.host.note to Accent
        teleop.host.active -> "Moving" to Ok
        else -> teleop.host.task to Dim
    }
    var menu by remember { mutableStateOf(false) }
    Row(Modifier.fillMaxWidth().padding(start = 8.dp), Arrangement.spacedBy(8.dp), Alignment.CenterVertically) {
        Box(Modifier.size(9.dp).background(color, CircleShape))
        Text(text, Modifier.weight(1f), fontSize = 15.sp, fontWeight = FontWeight.Medium, maxLines = 2, overflow = TextOverflow.Ellipsis)
        if (teleop.sendsCamera) Text("Camera on", color = Warn, fontSize = 15.sp)
        if (teleop.host.canRecord) {
            val count = teleop.host.episodes
            Text(
                if (teleop.host.recording) "${teleop.host.seconds} s" else if (count == 1) "1 episode" else "$count episodes",
                color = if (teleop.host.recording) Warn else Dim, fontSize = 15.sp,
            )
        }
        Box {
            TextButton({ menu = true }, Modifier.size(48.dp).semantics { contentDescription = "More" }, contentPadding = PaddingValues(0.dp)) {
                Text("⋮", color = Ink, fontSize = 22.sp)
            }
            DropdownMenu(menu, { menu = false }) {
                DropdownMenuItem({ Text("Set forward direction") }, { menu = false; teleop.press("align") })
                DropdownMenuItem({ Text("Disconnect") }, { menu = false; teleop.unpair() })
            }
        }
    }
}

@Composable
private fun Buttons(teleop: Teleop) {
    Row(horizontalArrangement = Arrangement.spacedBy(8.dp)) {
        val m = Modifier.weight(1f)
        if (teleop.host.recording) {
            BonkButton("Save", true, m) { teleop.press("save") }
            BonkButton("Discard", false, m) { teleop.press("discard") }
        } else {
            if (teleop.host.canRecord) BonkButton("Record", true, m) { teleop.press("record") }
            BonkButton("Reset scene", false, m) { teleop.press("reset") }
        }
    }
}

@Composable
private fun BonkButton(label: String, primary: Boolean, modifier: Modifier, onClick: () -> Unit) {
    Button(
        onClick, modifier.heightIn(min = 48.dp), shape = RoundedCornerShape(14.dp),
        colors = ButtonDefaults.buttonColors(if (primary) Accent else Panel, if (primary) OnAccent else Ink),
    ) { Text(label, fontSize = 16.sp, fontWeight = FontWeight.SemiBold, maxLines = 1) }
}

/** The one control: hold to move the robot, slide or pinch for the gripper. The two jaws show
 *  the gripper you are commanding. */
@Composable
private fun HoldPad(teleop: Teleop, enabled: Boolean) {
    val held = teleop.held
    val grip = teleop.grip
    BoxWithConstraints(
        Modifier.fillMaxWidth().height(168.dp).alpha(if (enabled) 1f else 0.4f).clip(RoundedCornerShape(28.dp))
            .background(if (held) Accent else Panel),
        Alignment.Center,
    ) {
        for (side in listOf(-1, 1)) {
            Box(
                Modifier.offset(x = (8.dp + maxWidth * 0.36f * (1 - grip)) * side).size(14.dp, 76.dp)
                    .background(if (held) OnAccent else Accent, RoundedCornerShape(7.dp)),
            )
        }
        if (!held && grip < 0.4f) {
            Column(horizontalAlignment = Alignment.CenterHorizontally) {
                Text("Hold to move", fontSize = 20.sp, fontWeight = FontWeight.Bold)
                Text("Slide down to grip", color = Dim)
            }
        }
        AndroidView(::TouchPad, Modifier.fillMaxSize()) {
            it.changed = teleop::touch
            it.accepts = enabled
        }
    }
}

/** Raw touches: Compose gestures wait for slop, and drop the hold when a second finger lands. */
private class TouchPad(context: Context) : View(context) {
    var changed: (List<Pair<Float, Float>>) -> Unit = {}
    var accepts = true
        set(value) {
            if (field && !value) post { changed(emptyList()) }
            field = value
        }

    init {
        contentDescription = "Hold to move the robot. Slide down to close the gripper."
    }

    @SuppressLint("ClickableViewAccessibility")
    override fun onTouchEvent(e: MotionEvent): Boolean {
        if (!accepts) return false
        val lifted = if (e.actionMasked == MotionEvent.ACTION_POINTER_UP) e.actionIndex else -1
        val ended = e.actionMasked == MotionEvent.ACTION_UP || e.actionMasked == MotionEvent.ACTION_CANCEL
        val scale = resources.displayMetrics.density
        changed(if (ended) emptyList() else (0 until e.pointerCount).filter { it != lifted }.map { e.getX(it) / scale to e.getY(it) / scale })
        return true
    }
}

@Composable
private fun RobotView(track: VideoTrack) {
    key(track) {
        AndroidView(
            factory = { context ->
                SurfaceViewRenderer(context).apply {
                    init(Link.egl.eglBaseContext, null)
                    setScalingType(RendererCommon.ScalingType.SCALE_ASPECT_FIT)
                    track.addSink(this)
                }
            },
            modifier = Modifier.fillMaxSize(),
            onRelease = { renderer ->
                runCatching { track.removeSink(renderer) } // the track may already be gone with its link
                renderer.release()
            },
        )
    }
}

/** The emulator cannot track itself: dragging on the picture moves an imaginary phone. */
private fun emulatorDrag(teleop: Teleop): Modifier = if (!PoseSource.EMULATOR) Modifier else Modifier.pointerInput(Unit) {
    var x = 0f
    var y = 0f
    detectDragGestures(
        onDragStart = { teleop.poses.clutch = true },
        onDragEnd = { teleop.poses.clutch = false },
        onDragCancel = { teleop.poses.clutch = false },
    ) { _, d ->
        x += d.x / density / 1000
        y -= d.y / density / 1000
        teleop.poses.simulated = floatArrayOf(x, y, 0f)
    }
}
