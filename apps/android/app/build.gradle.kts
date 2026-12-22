plugins {
    id("com.android.application")
    id("org.jetbrains.kotlin.plugin.compose")
}

android {
    namespace = "science.bonk.teleop"
    compileSdk { version = release(37) { minorApiLevel = 2 } }
    defaultConfig {
        applicationId = "science.bonk.teleop"
        minSdk = 26
        targetSdk = 36
        versionCode = 1
        versionName = "0.1.1"
        ndk { abiFilters += "arm64-v8a" }
    }
    buildFeatures { compose = true }
    // The unit tests read the vectors every implementation shares.
    sourceSets["test"].resources.srcDir("../../../protocol")
}

dependencies {
    implementation(platform("androidx.compose:compose-bom:2026.12.00"))
    implementation("androidx.compose.material3:material3")
    implementation("androidx.activity:activity-compose:1.13.1")
    implementation("com.google.ar:core:1.58.0")
    implementation("com.google.android.gms:play-services-code-scanner:16.1.0")
    implementation("io.getstream:stream-webrtc-android:1.3.10")
    testImplementation("junit:junit:4.13.2")
    testImplementation("org.json:json:20250517")
}
