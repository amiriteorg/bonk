import ARKit
import SwiftUI

@main
struct BonkScanApp: App {
    var body: some Scene {
        WindowGroup {
            RootView()
                .preferredColorScheme(.dark)
        }
    }
}

/// Scans on LiDAR devices; everywhere else explains why and offers the plain playground.
struct RootView: View {
    private let hasLiDAR = ARWorldTrackingConfiguration.supportsFrameSemantics(.sceneDepth)

    var body: some View {
        if hasLiDAR {
            ScanScreen()
        } else {
            UnsupportedView()
        }
    }
}

struct UnsupportedView: View {
    @State private var bridge: WebBridge?

    var body: some View {
        if let bridge {
            PlaygroundView(bridge: bridge)
        } else {
            VStack(spacing: 18) {
                Image(systemName: "sensor.fill")
                    .font(.system(size: 44))
                    .foregroundStyle(Color.bonkAccent)
                Text("Bonk Scan needs a LiDAR iPhone or iPad Pro")
                    .font(.title2.bold())
                    .multilineTextAlignment(.center)
                Text("This device has no LiDAR depth sensor, so it can't scan a room. You can still play with the sample desk scene.")
                    .font(.callout)
                    .foregroundStyle(.secondary)
                    .multilineTextAlignment(.center)
                Button("Open playground", action: openPlayground)
                .buttonStyle(.borderedProminent)
                .tint(Color.bonkAccent)
                .foregroundStyle(.black)
            }
            .padding(32)
            .frame(maxWidth: 460)
            .frame(maxWidth: .infinity, maxHeight: .infinity)
            .background(Color.bonkBackground.ignoresSafeArea())
            #if DEBUG
            // `xcrun simctl launch <udid> science.bonk.scan -openPlayground` skips the tap in automated checks.
            .onAppear { if ProcessInfo.processInfo.arguments.contains("-openPlayground") { openPlayground() } }
            #endif
        }
    }

    private func openPlayground() {
        let bridge = WebBridge(store: FrameStore())
        bridge.load(nativeScan: false)
        self.bridge = bridge
    }
}

extension Color {
    static let bonkBackground = Color(red: 0x0e / 255, green: 0x0f / 255, blue: 0x13 / 255)
    static let bonkAccent = Color(red: 1, green: 0xbd / 255, blue: 0x2e / 255)
}
