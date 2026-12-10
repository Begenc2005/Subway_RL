plugins {
    id("com.android.application")
    id("org.jetbrains.kotlin.android")
}

android {
    namespace = "com.subwayrl.agent"
    compileSdk = 34

    defaultConfig {
        applicationId = "com.subwayrl.agent"
        minSdk = 26
        targetSdk = 34
        versionCode = 4
        versionName = "0.4.0"
        ndk {
            // Telefonlar için yeterli; emülatör gerekirse "x86_64" ekleyin
            abiFilters += listOf("arm64-v8a", "armeabi-v7a")
        }
    }

    // Sabit imza anahtarı: yerelde, CI'da ve Releases'teki tüm APK'lar AYNI imzaya sahip olur,
    // böylece yeni sürüm eskisini silmeden üzerine kurulur. Tez/araştırma projesi olduğu için
    // anahtar bilerek repoda tutulur (Play Store'a yüklenecek bir uygulama için bunu YAPMAYIN).
    signingConfigs {
        create("subwayrl") {
            storeFile = rootProject.file("keystore/subwayrl.jks")
            storePassword = "subwayrl"
            keyAlias = "subwayrl"
            keyPassword = "subwayrl"
        }
    }

    buildTypes {
        release {
            isMinifyEnabled = false
            signingConfig = signingConfigs.getByName("subwayrl")
        }
        debug {
            signingConfig = signingConfigs.getByName("subwayrl")
        }
    }
    compileOptions {
        sourceCompatibility = JavaVersion.VERSION_17
        targetCompatibility = JavaVersion.VERSION_17
    }
    kotlinOptions {
        jvmTarget = "17"
    }
}

dependencies {
    implementation("com.microsoft.onnxruntime:onnxruntime-android:1.20.0")
}
