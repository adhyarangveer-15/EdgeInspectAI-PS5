package com.example.edgeinspect

import android.content.Context
import android.graphics.BitmapFactory
import android.os.BatteryManager
import android.os.SystemClock
import org.json.JSONArray
import org.json.JSONObject
import java.io.File
import java.util.Locale

object VisionBenchmark {
    fun run(context: Context, cancelled: () -> Boolean): File {
        val output=File(context.filesDir,"vision-benchmark.json")
        val samples=listOf("sample_missing_hole.jpg","steel_metal_surface_crack.jpg","review_bottle_broken_small.jpg")
        val rows=JSONArray()
        val battery=context.getSystemService(BatteryManager::class.java)
        // Reverse order on the second block to limit the effect of warm-up and thermals.
        for (block in 0..1) for ((index,sample) in samples.withIndex()) {
            val image=context.assets.open("samples/$sample").use { BitmapFactory.decodeStream(it) }
            try {
                val modes=if(index==2) listOf("surface") else if(index==0) listOf("fast","detail","int8") else listOf("fast","detail")
                for (mode in modes) for (engine in if (block==0) VisionEngine.entries.toList() else VisionEngine.entries.reversed()) {
                    if(cancelled()) return output
                    val row=JSONObject().put("sample",sample).put("mode",mode).put("requested",engine.name).put("block",block)
                    try {
                        fun measure(actual: () -> String, detect: ()->List<Recognition>) {
                            detect()
                            row.put("runtime",actual())
                            val times=JSONArray()
                            val currents=JSONArray()
                            val elapsedStart=SystemClock.elapsedRealtimeNanos()
                            for(i in 0 until 8) {
                                if(cancelled()) break
                                val start=SystemClock.elapsedRealtimeNanos()
                                val hits=detect()
                                times.put((SystemClock.elapsedRealtimeNanos()-start)/1e6)
                                val ua=battery.getIntProperty(BatteryManager.BATTERY_PROPERTY_CURRENT_NOW)
                                if (ua!=Int.MIN_VALUE) currents.put(ua)
                                if (i==0) row.put("hits",JSONArray(hits.map {
                                    listOf(it.label,it.confidence,it.x1,it.y1,it.x2,it.y2)
                                }))
                            }
                            row.put("latency_ms",times).put("net_battery_current_uA",currents)
                                .put("elapsed_ms",(SystemClock.elapsedRealtimeNanos()-elapsedStart)/1e6)
                        }
                        if (index==2) SurfaceDetector(context,engine).use { d ->
                            measure({ d.runtimeDescription }) { d.detect(image,"packaging") }
                        } else YoloDetector(context,if (index==0) YoloModel.PCB else YoloModel.STEEL,
                            detailed=mode!="fast",engine=engine,quantizedPcb=mode=="int8").use { d ->
                                measure({ d.runtimeDescription }) { d.detect(image,.45f,.45f) }
                            }
                        // Trace only a separate inference so event instrumentation cannot inflate timings.
                        if (block==0 && mode in setOf("fast","surface","int8")) {
                            if(index==2) SurfaceDetector(context,engine,true).use { it.detect(image,"packaging") }
                            else YoloDetector(context,if(index==0)YoloModel.PCB else YoloModel.STEEL,
                                mode=="int8",engine,true,mode=="int8").use { it.detect(image,.45f,.45f) }
                        }
                    } catch (e: Exception) { row.put("error",e.message ?: e.javaClass.simpleName) }
                    rows.put(row)
                    val temp=File(context.filesDir,"vision-benchmark.tmp")
                    temp.writeText(rows.toString(2))
                    java.nio.file.Files.move(temp.toPath(),output.toPath(),java.nio.file.StandardCopyOption.REPLACE_EXISTING)
                }
            } finally {image.recycle()}
        }
        return output
    }
}
