package science.bonk.teleop

import android.content.Context
import android.os.Build
import java.io.IOException
import java.net.HttpURLConnection
import java.net.URL
import java.nio.ByteBuffer
import java.security.SecureRandom
import java.util.concurrent.CompletableFuture
import java.util.concurrent.CountDownLatch
import java.util.concurrent.TimeUnit
import org.json.JSONObject
import org.webrtc.DataChannel
import org.webrtc.DefaultVideoDecoderFactory
import org.webrtc.DefaultVideoEncoderFactory
import org.webrtc.EglBase
import org.webrtc.IceCandidate
import org.webrtc.MediaConstraints
import org.webrtc.MediaStream
import org.webrtc.MediaStreamTrack
import org.webrtc.PeerConnection
import org.webrtc.PeerConnectionFactory
import org.webrtc.RtpParameters
import org.webrtc.RtpTransceiver
import org.webrtc.SdpObserver
import org.webrtc.SessionDescription
import org.webrtc.VideoFrame
import org.webrtc.VideoTrack

/** The computer said no; trying again will not help. */
class Refused(message: String) : Exception(message)

/** One WebRTC connection. Make a new one to reconnect. Callbacks arrive on WebRTC's threads. */
class Link(context: Context, private val pairing: Pairing, private val events: Events) : PeerConnection.Observer {
    interface Events {
        fun connected(link: Link)
        fun lost(link: Link)
        fun message(link: Link, message: JSONObject)
    }

    private val factory = factory(context)
    private val pc: PeerConnection
    private val pose: DataChannel
    private val ctrl: DataChannel
    private val source = factory.createVideoSource(false)
    private val gathered = CountDownLatch(1)
    val view: VideoTrack
    var hostName = ""
        private set
    var wantsCamera = false
        private set
    private var closed = false

    init {
        // Local network only: no STUN, nothing leaves it.
        val config = PeerConnection.RTCConfiguration(emptyList()).apply {
            sdpSemantics = PeerConnection.SdpSemantics.UNIFIED_PLAN
        }
        pc = checkNotNull(factory.createPeerConnection(config, this))
        // A late pose is worthless; the next one replaces it.
        pose = pc.createDataChannel("pose", DataChannel.Init().apply { ordered = false; maxRetransmits = 0 })
        ctrl = pc.createDataChannel("ctrl", DataChannel.Init())
        ctrl.registerObserver(object : DataChannel.Observer {
            override fun onBufferedAmountChange(previous: Long) = Unit
            override fun onStateChange() {
                if (ctrl.state() != DataChannel.State.OPEN) return
                press(JSONObject(mapOf("t" to "hello", "platform" to "Android", "model" to Build.MODEL, "app" to "0.1.0")))
                events.connected(this@Link)
            }
            override fun onMessage(buffer: DataChannel.Buffer) {
                val bytes = ByteArray(buffer.data.remaining()).also { buffer.data.get(it) }
                val message = runCatching { JSONObject(String(bytes)) }.getOrNull() ?: return
                if (message.optString("t") == "ping") {
                    press(JSONObject(mapOf("t" to "pong", "h" to message.optDouble("h"), "p" to PoseSource.now())))
                } else {
                    events.message(this@Link, message)
                }
            }
        })
        val transceiver = pc.addTransceiver(
            factory.createVideoTrack("camera", source),
            RtpTransceiver.RtpTransceiverInit(RtpTransceiver.RtpTransceiverDirection.SEND_RECV),
        )
        transceiver.sender.parameters = transceiver.sender.parameters.apply {
            degradationPreference = RtpParameters.DegradationPreference.MAINTAIN_RESOLUTION
        }
        view = transceiver.receiver.track() as VideoTrack
    }

    /** Blocking. Throws [Refused], or [IOException] when the computer cannot be reached. */
    fun connect() {
        val offer = CompletableFuture<SessionDescription>()
        pc.createOffer(Sdp(offer), MediaConstraints())
        val local = CompletableFuture<SessionDescription>()
        pc.setLocalDescription(Sdp(local), offer.get(5, TimeUnit.SECONDS))
        local.get(5, TimeUnit.SECONDS)
        gathered.await(2, TimeUnit.SECONDS) // no trickle: one request carries every candidate

        val sdp = pc.localDescription.description
        val nonce = ByteArray(16).also { SecureRandom().nextBytes(it) }.joinToString("") { "%02x".format(it) }
        val body = JSONObject(
            mapOf("v" to WIRE_VERSION, "nonce" to nonce, "sdp" to sdp, "mac" to pairing.sign("offer", nonce, sdp)),
        )
        val http = URL("http://${pairing.host}/offer").openConnection() as HttpURLConnection
        val answer = try {
            http.connectTimeout = 4000
            http.readTimeout = 8000
            http.doOutput = true
            http.setRequestProperty("Content-Type", "application/json")
            http.outputStream.use { it.write(body.toString().toByteArray()) }
            if (http.responseCode != 200) {
                val text = http.errorStream?.use { String(it.readBytes()) }.orEmpty()
                throw Refused(
                    runCatching { JSONObject(text).getString("error") }.getOrDefault("The computer refused the connection."),
                )
            }
            JSONObject(http.inputStream.use { String(it.readBytes()) })
        } finally {
            http.disconnect()
        }
        val (remote, config) = answer.getString("sdp") to answer.getString("config")
        if (!pairing.verify(answer.getString("mac"), "answer", nonce, remote, config)) {
            throw Refused("That computer doesn't match the code you scanned.")
        }
        JSONObject(config).let { hostName = it.getString("name"); wantsCamera = it.getBoolean("camera") }
        val done = CompletableFuture<SessionDescription>()
        pc.setRemoteDescription(Sdp(done), SessionDescription(SessionDescription.Type.ANSWER, remote))
        done.get(5, TimeUnit.SECONDS)
    }

    @Synchronized fun send(packet: PosePacket) {
        if (closed || pose.state() != DataChannel.State.OPEN || pose.bufferedAmount() > 600) return
        pose.send(DataChannel.Buffer(ByteBuffer.wrap(packet.encode()), true))
    }

    @Synchronized fun push(frame: VideoFrame) {
        if (!closed) source.capturerObserver.onFrameCaptured(frame)
    }

    @Synchronized fun press(message: JSONObject) {
        if (closed || ctrl.state() != DataChannel.State.OPEN) return
        ctrl.send(DataChannel.Buffer(ByteBuffer.wrap(message.toString().toByteArray()), false))
    }

    /** Call off WebRTC's own threads: disposing waits for them. */
    fun close() {
        synchronized(this) {
            if (closed) return
            closed = true
        }
        ctrl.unregisterObserver()
        pc.dispose()
        source.dispose()
    }

    private class Sdp(private val result: CompletableFuture<SessionDescription>) : SdpObserver {
        override fun onCreateSuccess(sdp: SessionDescription) { result.complete(sdp) }
        override fun onSetSuccess() { result.complete(null) }
        override fun onCreateFailure(error: String?) { result.completeExceptionally(IOException(error)) }
        override fun onSetFailure(error: String?) { result.completeExceptionally(IOException(error)) }
    }

    override fun onConnectionChange(state: PeerConnection.PeerConnectionState) {
        if (state == PeerConnection.PeerConnectionState.FAILED || state == PeerConnection.PeerConnectionState.DISCONNECTED) {
            events.lost(this)
        }
    }
    override fun onIceGatheringChange(state: PeerConnection.IceGatheringState) {
        if (state == PeerConnection.IceGatheringState.COMPLETE) gathered.countDown()
    }
    override fun onSignalingChange(state: PeerConnection.SignalingState) = Unit
    override fun onIceConnectionChange(state: PeerConnection.IceConnectionState) = Unit
    override fun onIceConnectionReceivingChange(receiving: Boolean) = Unit
    override fun onIceCandidate(candidate: IceCandidate) = Unit
    override fun onIceCandidatesRemoved(candidates: Array<out IceCandidate>) = Unit
    override fun onAddStream(stream: MediaStream) = Unit
    override fun onRemoveStream(stream: MediaStream) = Unit
    override fun onDataChannel(channel: DataChannel) = Unit
    override fun onRenegotiationNeeded() = Unit

    companion object {
        val egl: EglBase by lazy { EglBase.create() }
        private var shared: PeerConnectionFactory? = null

        @Synchronized private fun factory(context: Context) = shared ?: run {
            PeerConnectionFactory.initialize(
                PeerConnectionFactory.InitializationOptions.builder(context.applicationContext).createInitializationOptions(),
            )
            PeerConnectionFactory.builder()
                .setVideoEncoderFactory(DefaultVideoEncoderFactory(egl.eglBaseContext, true, true))
                .setVideoDecoderFactory(DefaultVideoDecoderFactory(egl.eglBaseContext))
                .createPeerConnectionFactory().also { shared = it }
        }
    }
}
