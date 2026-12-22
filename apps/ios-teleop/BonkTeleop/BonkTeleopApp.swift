import SwiftUI

@main
struct BonkTeleopApp: App {
    @State private var teleop = Teleop()
    @Environment(\.scenePhase) private var scenePhase

    var body: some Scene {
        WindowGroup {
            Group {
                if teleop.phase == .unpaired { PairScreen() } else { DriveScreen() }
            }
            .environment(teleop)
            .preferredColorScheme(.dark)
            .onOpenURL { teleop.open($0.absoluteString) }
            .onChange(of: scenePhase) { if scenePhase != .active { teleop.suspend() } }
        }
    }
}

extension Color {
    static let bonkBackground = Color(red: 0.055, green: 0.059, blue: 0.075)
    static let bonkPanel = Color(red: 0.11, green: 0.117, blue: 0.145)
    static let bonkAccent = Color(red: 1, green: 0.741, blue: 0.18)
    static let bonkInk = Color(red: 0.106, green: 0.075, blue: 0)
    static let bonkOK = Color(red: 0.353, green: 0.82, blue: 0.604)
    static let bonkWarn = Color(red: 1, green: 0.478, blue: 0.349)
}
