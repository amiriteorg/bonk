import SwiftUI
@preconcurrency import WebRTC

struct DriveScreen: View {
    @Environment(Teleop.self) private var teleop

    var body: some View {
        VStack(spacing: 12) {
            header
            ZStack {
                if let track = teleop.view { RobotView(track: track) }
                if teleop.phase == .connecting {
                    VStack(spacing: 12) {
                        ProgressView()
                        Text(teleop.problem ?? "Connecting").multilineTextAlignment(.center).foregroundStyle(.secondary)
                    }
                    .padding(24)
                }
            }
            .aspectRatio(2 / 3, contentMode: .fit)
            .frame(maxWidth: .infinity, maxHeight: .infinity)
            #if targetEnvironment(simulator)
                .contentShape(.rect)
                .gesture(simulatedMotion)
            #endif

            if teleop.phase == .connected { buttons }
            HoldPad()
                .frame(height: 168)
                .disabled(teleop.phase != .connected)
                .opacity(teleop.phase == .connected ? 1 : 0.4)
        }
        .padding(.horizontal, 12)
        .padding(.bottom, 4)
        .background(Color.bonkBackground.ignoresSafeArea())
        .persistentSystemOverlays(.hidden)
        .defersSystemGestures(on: .bottom)
    }

    private var header: some View {
        HStack(spacing: 8) {
            Circle().fill(status.color).frame(width: 9, height: 9)
            Text(status.text).font(.subheadline.weight(.medium)).lineLimit(2).minimumScaleFactor(0.8)
            Spacer(minLength: 8)
            if teleop.sendsCamera {
                Image(systemName: "video.fill").foregroundStyle(Color.bonkWarn)
                    .accessibilityLabel("The phone camera is being sent to \(teleop.hostName)")
            }
            if teleop.host.can_record {
                Text(teleop.host.recording ? "\(teleop.host.seconds) s" : "^[\(teleop.host.episodes) episode](inflect: true)")
                    .font(.subheadline.monospacedDigit())
                    .foregroundStyle(teleop.host.recording ? Color.bonkWarn : .secondary)
            }
            Menu {
                Button("Set forward direction", systemImage: "location.north.line") { teleop.press("align") }
                Button("Disconnect", systemImage: "xmark", role: .destructive) { teleop.unpair() }
            } label: {
                Image(systemName: "ellipsis").frame(width: 44, height: 44).contentShape(.rect)
            }
            .tint(.primary)
            .accessibilityLabel("More")
        }
        .padding(.leading, 8)
    }

    private var status: (text: String, color: Color) {
        if teleop.phase == .connecting { return ("Connecting", .bonkWarn) }
        if !teleop.tracking.good { return (teleop.tracking.hint, .bonkWarn) }
        if !teleop.host.note.isEmpty { return (teleop.host.note, .bonkAccent) }
        return teleop.host.active ? ("Moving", .bonkOK) : (teleop.host.task, .secondary)
    }

    private var buttons: some View {
        HStack(spacing: 8) {
            if teleop.host.recording {
                Button("Save") { teleop.press("save") }.buttonStyle(BonkButton(primary: true))
                Button("Discard") { teleop.press("discard") }.buttonStyle(BonkButton())
            } else {
                if teleop.host.can_record {
                    Button("Record") { teleop.press("record") }.buttonStyle(BonkButton(primary: true))
                }
                Button("Reset scene") { teleop.press("reset") }.buttonStyle(BonkButton())
            }
        }
    }

    #if targetEnvironment(simulator)
        private var simulatedMotion: some Gesture {
            DragGesture(minimumDistance: 0).onChanged { g in
                teleop.poses.controls.withLock {
                    $0.clutch = true
                    $0.drag = SIMD3(Float(g.translation.width), -Float(g.translation.height), 0) / 1000
                }
            }
            .onEnded { _ in teleop.poses.controls.withLock { $0.clutch = false } }
        }
    #endif
}

/// The one control: hold to move the robot, slide or pinch for the gripper. The two jaws
/// show the gripper you are commanding.
private struct HoldPad: View {
    @Environment(Teleop.self) private var teleop

    var body: some View {
        let held = teleop.grip.clutch, grip = teleop.grip.grip
        ZStack {
            RoundedRectangle(cornerRadius: 28).fill(held ? Color.bonkAccent : Color.bonkPanel)
            GeometryReader { box in
                let jaw = 14.0, open = box.size.width * 0.36
                ForEach([-1.0, 1.0], id: \.self) { side in
                    RoundedRectangle(cornerRadius: jaw / 2)
                        .fill(held ? Color.bonkInk : Color.bonkAccent)
                        .frame(width: jaw, height: 76)
                        .position(
                            x: box.size.width / 2 + side * (jaw / 2 + 1 + open * (1 - grip)), y: box.size.height / 2)
                }
            }
            if !held && grip < 0.4 {
                VStack(spacing: 4) {
                    Text("Hold to move").font(.title3.bold())
                    Text("Slide down to grip").foregroundStyle(.secondary)
                }
            }
            TouchPad { teleop.touch($0) }
        }
        .animation(.easeOut(duration: 0.12), value: held)
        .accessibilityElement()
        .accessibilityLabel("Hold to move the robot. Slide down to close the gripper.")
        .accessibilityValue("Gripper \(Int(grip * 100)) percent closed")
        .accessibilityAddTraits(.allowsDirectInteraction)
    }
}

/// Raw touches. SwiftUI gestures add a delay and drop the hold when a second finger lands.
private struct TouchPad: UIViewRepresentable {
    let changed: ([CGPoint]) -> Void

    func makeUIView(context: Context) -> Pad {
        let pad = Pad()
        pad.isMultipleTouchEnabled = true
        pad.backgroundColor = .clear
        return pad
    }

    func updateUIView(_ pad: Pad, context: Context) {
        pad.changed = changed
        pad.isUserInteractionEnabled = context.environment.isEnabled
    }

    final class Pad: UIView {
        var changed: ([CGPoint]) -> Void = { _ in }
        private var down: [UITouch] = []  // in the order they landed, so pairs stay paired

        private func report() { changed(down.map { $0.location(in: self) }) }

        override func touchesBegan(_ touches: Set<UITouch>, with event: UIEvent?) {
            down += touches
            report()
        }
        override func touchesMoved(_ touches: Set<UITouch>, with event: UIEvent?) { report() }
        override func touchesEnded(_ touches: Set<UITouch>, with event: UIEvent?) {
            down.removeAll(where: touches.contains)
            report()
        }
        override func touchesCancelled(_ touches: Set<UITouch>, with event: UIEvent?) { touchesEnded(touches, with: event) }

        override var isUserInteractionEnabled: Bool {
            didSet {
                if !isUserInteractionEnabled && !down.isEmpty {
                    down = []
                    DispatchQueue.main.async { self.report() }
                }
            }
        }
    }
}

private struct RobotView: UIViewRepresentable {
    let track: RTCVideoTrack

    func makeUIView(context: Context) -> RTCMTLVideoView {
        let view = RTCMTLVideoView()
        view.videoContentMode = .scaleAspectFit
        view.clipsToBounds = true
        view.layer.cornerRadius = 20
        track.add(view)
        context.coordinator.track = track
        return view
    }

    func updateUIView(_ view: RTCMTLVideoView, context: Context) {
        guard context.coordinator.track !== track else { return }
        context.coordinator.track?.remove(view)
        track.add(view)
        context.coordinator.track = track
    }

    static func dismantleUIView(_ view: RTCMTLVideoView, coordinator: Coordinator) { coordinator.track?.remove(view) }

    func makeCoordinator() -> Coordinator { Coordinator() }
    final class Coordinator { var track: RTCVideoTrack? }
}
