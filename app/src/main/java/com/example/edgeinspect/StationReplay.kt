package com.example.edgeinspect

import android.graphics.*
import java.io.File
import java.util.Random
import java.util.zip.ZipFile
import org.json.JSONArray
import org.json.JSONObject
import kotlin.math.roundToInt

/** Debug fixture replay. Synthetic exposures and presentation times are explicitly labeled. */
internal object StationReplay {
    fun run(dir: File, detect: (Bitmap) -> List<Recognition>,
            paired: (Bitmap, Bitmap) -> List<Recognition>, closing: () -> Boolean) {
        val destination = File(dir, "station-result.json")
        val output = JSONObject()
        val rows = JSONArray()
        try {
            ZipFile(File(dir, "station-fixtures.zip")).use { zip ->
                fun read(name: String) = zip.getInputStream(zip.getEntry(name)).use { BitmapFactory.decodeStream(it) }
                val keys = zip.entries().asSequence().map { it.name }.filter { it.endsWith("_test.jpg") }
                    .map { it.removeSuffix("_test.jpg") }.sorted().toList()
                require(keys.isNotEmpty())
                for (gain in listOf(1f, .72f)) {
                    val gate = LivePartGate()
                    val rng = Random(20261121L)
                    val paint = Paint(Paint.FILTER_BITMAP_FLAG)
                    fun background(frame: Int): Bitmap {
                        val bmp = Bitmap.createBitmap(640, 640, Bitmap.Config.ARGB_8888)
                        val shade = ((178 + rng.nextInt(9))*gain).roundToInt()
                        bmp.eraseColor(Color.rgb(shade,shade,shade))
                        val shadow = (shade*.91).roundToInt()
                        paint.color = Color.rgb(shadow,shadow,shadow)
                        Canvas(bmp).drawRect((frame*3%640).toFloat(),0f,640f,640f,paint)
                        paint.color = Color.WHITE
                        return bmp
                    }
                    val baseline = background(0)
                    gate.calibrate(stationGrid(baseline))
                    baseline.recycle()
                    var emptyEvents = 0
                    var active = false
                    for (i in 0 until 240) {
                        if (closing()) return
                        val bmp = background(i)
                        val alert = gate.hasPart(stationGrid(bmp)) && gate.confirmed(detect(bmp)).isNotEmpty()
                        if (alert && !active) emptyEvents++
                        active = alert
                        bmp.recycle()
                    }
                    rows.put(JSONObject().put("gain",gain.toDouble()).put("type","empty")
                        .put("simulated_seconds",60).put("events",emptyEvents))
                    fun expose(original: Bitmap): Bitmap {
                        val result = Bitmap.createBitmap(640,640,Bitmap.Config.ARGB_8888)
                        val p = Paint().apply {
                            colorFilter = ColorMatrixColorFilter(ColorMatrix().also { it.setScale(gain,gain,gain,1f) })
                        }
                        Canvas(result).drawBitmap(original,null,Rect(0,0,640,640),p)
                        return result
                    }
                    for (key in keys) {
                        val golden = read(key+"_temp.jpg")
                        val original = read(key+"_test.jpg")
                        val ref = expose(golden)
                        for (clean in listOf(true,false)) {
                            if (closing()) return
                            val scan = expose(if(clean) golden else original)
                            val row = JSONObject().put("key",key).put("gain",gain.toDouble())
                                .put("type",if(clean) "clean" else "defective")
                            try {
                                val boxes = paired(scan,ref)
                                row.put("registered_boxes",JSONArray().also { a -> boxes.forEach { b ->
                                    a.put(JSONArray(listOf(b.confidence,b.classId,listOf(b.x1,b.y1,b.x2,b.y2))))
                                } })
                            } catch (e: IllegalArgumentException) { row.put("abstention",e.message) }
                            gate.resetTracks()
                            var flagged = false
                            var rawFlag = false
                            var present = 0
                            for (frame in 0 until 4) {
                                val view = background(frame)
                                val offset = 54+frame*4
                                Canvas(view).drawBitmap(scan,null,Rect(offset,64,offset+512,576),paint)
                                if (gate.hasPart(stationGrid(view))) {
                                    present++
                                    val hits = detect(view)
                                    rawFlag = rawFlag || hits.isNotEmpty()
                                    if (gate.confirmed(hits).isNotEmpty()) flagged = true
                                }
                                view.recycle()
                            }
                            rows.put(row.put("present_frames",present).put("candidate_any",rawFlag).put("alert",flagged))
                            scan.recycle()
                        }
                        ref.recycle(); original.recycle(); golden.recycle()
                    }
                }
            }
            output.put("rows", rows)
        } catch (e: Exception) { output.put("error",e.toString()) }
        val tmp = File(dir,"station-result.tmp")
        tmp.writeText(output.toString())
        check(tmp.renameTo(destination))
    }
}
