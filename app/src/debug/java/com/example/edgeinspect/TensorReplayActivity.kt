package com.example.edgeinspect

import android.app.Activity
import android.graphics.BitmapFactory
import android.os.Bundle
import android.os.SystemClock
import org.json.JSONArray
import org.json.JSONObject
import java.io.File
import java.nio.ByteBuffer
import java.nio.ByteOrder
import java.nio.FloatBuffer
import java.security.MessageDigest

/** Debug-only entry point. Reads an explicit replay fixture from app-private cache. */
class TensorReplayActivity : Activity() {
    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)
        Thread {
            val dir = File(cacheDir, "tensor-replay").apply { mkdirs() }
            val report = JSONObject()
            try {
                val engine = VisionEngine.valueOf(requireNotNull(intent.getStringExtra("engine")))
                val domain = requireNotNull(intent.getStringExtra("domain"))
                val file = File(dir, "fixture.png")
                val image = requireNotNull(BitmapFactory.decodeFile(file.path))
                val capture = { name: String, values: FloatBuffer ->
                    val bytes = ByteBuffer.allocate(values.remaining() * 4).order(ByteOrder.LITTLE_ENDIAN)
                    bytes.asFloatBuffer().put(values)
                    File(dir, "$name.f32").writeBytes(bytes.array())
                }
                fun measure(run: () -> List<Recognition>) {
                    val timings = JSONArray()
                    repeat(5) {
                        val start = SystemClock.elapsedRealtimeNanos()
                        run()
                        timings.put((SystemClock.elapsedRealtimeNanos() - start) / 1e6)
                    }
                    report.put("warm_ms", timings)
                }
                val asset: String
                val hits = if (domain == "pcb" || domain == "steel") {
                    val model = if (domain == "pcb") YoloModel.PCB else YoloModel.STEEL
                    YoloDetector(this, model, engine = engine).use {
                        val boxes = it.detect(image, .45f, .45f, capture)
                        val base = if (domain == "pcb") "pcb_fast" else "steel_neu"
                        asset = base + if (it.runtimeDescription.startsWith("LiteRT")) ".tflite" else ".onnx"
                        report.put("actual", it.runtimeDescription)
                        measure { it.detect(image, .45f, .45f) }
                        boxes
                    }
                } else {
                    asset = "surface.onnx"
                    SurfaceDetector(this, engine).use {
                        val boxes = it.detect(image, domain, capture)
                        report.put("actual", it.runtimeDescription)
                        measure { it.detect(image, domain) }
                        boxes
                    }
                }
                image.recycle()
                fun hash(bytes: ByteArray) = MessageDigest.getInstance("SHA-256").digest(bytes)
                    .joinToString("") { "%02x".format(it) }
                report.put("fixture_sha256", hash(file.readBytes()))
                report.put("asset", asset)
                report.put("asset_sha256", assets.open(asset).use { hash(it.readBytes()) })
                report.put("model", android.os.Build.MODEL)
                report.put("api", android.os.Build.VERSION.SDK_INT)
                report.put("requested", engine.name)
                report.put("hits", JSONArray(hits.map { listOf(it.label, it.confidence, it.x1, it.y1, it.x2, it.y2) }))
            } catch (e: Exception) {
                report.put("error", e.toString())
            } finally {
                val tmp = File(dir, "result.tmp")
                tmp.writeText(report.toString())
                check(tmp.renameTo(File(dir, "result.json")))
                runOnUiThread { finish() }
            }
        }.start()
    }
}
