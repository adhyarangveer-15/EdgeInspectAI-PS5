plugins {
    alias(libs.plugins.android.application)
}

android {
    namespace = "com.example.edgeinspect"
    compileSdk {
        version = release(37)
    }

    defaultConfig {
        val auditMode = providers.gradleProperty("isolatedAudit").isPresent
        applicationId = if (auditMode)
            "com.example.edgeinspect.offline.audit" else "com.example.edgeinspect.offline"
        manifestPlaceholders["appLabel"] = if (auditMode) "EdgeAI v2" else "EdgeAI v2 Pro"
        minSdk = 26
        targetSdk = 37
        versionCode = 1
        versionName = "1.0"

        testInstrumentationRunner = "androidx.test.runner.AndroidJUnitRunner"
    }

    buildTypes {
        release {
            optimization {
                enable = true
                packageScope = setOf("androidx.**", "kotlin.**", "kotlinx.**")
            }
        }
    }
    compileOptions {
        sourceCompatibility = JavaVersion.VERSION_11
        targetCompatibility = JavaVersion.VERSION_11
    }
    androidResources {
        noCompress += "onnx"
    }
}

dependencies {
    implementation(libs.androidx.activity.ktx)
    implementation(libs.androidx.appcompat)
    implementation(libs.androidx.constraintlayout)
    implementation(libs.androidx.core.ktx)
    implementation("androidx.exifinterface:exifinterface:1.3.2")
    implementation(libs.material)

    // ExecuTorch LLM runtime for the optional on-device Llama 3.2 advisor
    implementation("org.pytorch:executorch-android:1.5.1")

    // ONNX Runtime for Arm Cortex-A76 & NNAPI acceleration
    implementation("com.microsoft.onnxruntime:onnxruntime-android:1.17.0")

    implementation("org.tensorflow:tensorflow-lite:2.16.1")
    implementation("org.tensorflow:tensorflow-lite-gpu:2.16.1")
    implementation("org.tensorflow:tensorflow-lite-gpu-api:2.16.1")

    // CameraX for live camera preview
    val cameraxVersion = "1.3.4"
    implementation("androidx.camera:camera-core:$cameraxVersion")
    implementation("androidx.camera:camera-camera2:$cameraxVersion")
    implementation("androidx.camera:camera-lifecycle:$cameraxVersion")
    implementation("androidx.camera:camera-view:$cameraxVersion")

    testImplementation(libs.junit)
    androidTestImplementation(libs.androidx.espresso.core)
    androidTestImplementation(libs.androidx.junit)
}
