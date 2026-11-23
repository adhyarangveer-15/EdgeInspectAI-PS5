package com.example.edgeinspect

import android.content.Context
import android.graphics.BitmapFactory
import android.os.SystemClock
import android.util.Log
import org.json.JSONArray
import org.json.JSONObject
import java.io.File

/** Compare the very same letterboxed sample and decoded boxes on each backend. */
internal object AcceleratorTrial {
    fun run(context: Context, cancelled: () -> Boolean) {
        val rows = JSONArray()
        for (model in YoloModel.entries) {
            val sample = if (model == YoloModel.STEEL) "steel_metal_surface_crack.jpg" else "sample_missing_hole.jpg"
            val image = context.assets.open("samples/$sample").use(BitmapFactory::decodeStream)
            try {
                val modes = if (model == YoloModel.PCB) listOf("fast","detail","transfer") else listOf("fast","detail")
                for (mode in modes) for (engine in listOf(VisionEngine.XNNPACK, VisionEngine.NNAPI, VisionEngine.GPU)) {
                    if (cancelled()) return
                    val row = JSONObject().put("sample", sample).put("mode", mode).put("requested", engine.name)
                    Log.i("EdgeAccel", "BEGIN ${model.name} $mode ${engine.name}")
                    try {
                        YoloDetector(context, model, detailed = mode != "fast", engine = engine,
                            transferPcb = mode == "transfer").use { detector ->
                            val hits = detector.detect(image,.45f,.45f)
                            row.put("actual", detector.runtimeDescription).put("hits", JSONArray(hits.map {
                                listOf(it.label, it.confidence, it.x1, it.y1, it.x2, it.y2)
                            }))
                            val times = JSONArray()
                            repeat(5) {
                                val start = SystemClock.elapsedRealtimeNanos()
                                detector.detect(image,.45f,.45f)
                                times.put((SystemClock.elapsedRealtimeNanos()-start)/1e6)
                            }
                            row.put("warm_ms", times)
                        }
                    } catch (error: Exception) { row.put("error", error.toString()) }
                    Log.i("EdgeAccel", "END ${model.name} $mode ${engine.name}")
                    rows.put(row)
                }
            } finally { image.recycle() }
        }
        File(context.filesDir,"accelerator-trial.json").writeText(rows.toString(2))
    }
}
