package com.example.edgeinspect

import android.content.Context
import android.graphics.Bitmap
import ai.onnxruntime.OnnxTensor
import ai.onnxruntime.OrtEnvironment
import ai.onnxruntime.OrtSession
import org.json.JSONObject
import java.nio.ByteBuffer
import java.nio.ByteOrder

/** Domain-specific patch classifiers plus a learned normal-surface distance. Serial inference only. */
class SurfaceDetector(context: Context, engine: VisionEngine = VisionEngine.CPU, profile: Boolean = false) : AutoCloseable {
    private val size = 256
    private val grid = 32
    private val pixels = IntArray(size * size)
    private val input = ByteBuffer.allocateDirect(3 * pixels.size * 4)
        .order(ByteOrder.nativeOrder()).asFloatBuffer()
    private val env = OrtEnvironment.getEnvironment()
    private val domains = context.assets.open("surface.json").bufferedReader().use { JSONObject(it.readText()) }
    private val session = engine.open(context, "surface.onnx", profile)
    val runtimeDescription get() = "EfficientDet · ${session.engine.title}"

    fun detect(image: Bitmap, domain: String, capture: ((String, java.nio.FloatBuffer) -> Unit)? = null): List<Recognition> {
        val spec = domains.getJSONObject(domain)
        if (spec.optString("resize") == "area" && minOf(image.width, image.height) >= size) {
            areaPixels(image, size, pixels)
        } else {
            val resized = Bitmap.createScaledBitmap(image, size, size, true)
            resized.getPixels(pixels, 0, size, 0, 0, size, size)
            if (resized !== image) resized.recycle()
        }
        if (!hasSurfaceDetail(pixels, size)) throw InsufficientSurfaceDetail()
        for ((i, color) in pixels.withIndex()) {
            input.put(i, (color ushr 16 and 255) / 255f)
            input.put(i + pixels.size, (color ushr 8 and 255) / 255f)
            input.put(i + 2 * pixels.size, (color and 255) / 255f)
        }
        input.rewind()
        capture?.invoke("input-nchw", input.duplicate())
        val start = spec.getInt("start")
        val labels = spec.getJSONArray("labels")
        val thresholds = spec.getJSONArray("thresholds")
        val found = mutableListOf<Recognition>()
        OnnxTensor.createTensor(env, input, longArrayOf(1, 3, size.toLong(), size.toLong())).use { tensor ->
            session.handle.run(mapOf("image" to tensor)).use { result ->
                val maps = (result[0] as OnnxTensor).floatBuffer
                capture?.invoke("output", maps.duplicate())
                val gate = if (spec.has("review_channel")) {
                    val offset = spec.getInt("review_channel") * grid * grid
                    if (spec.optString("review_reduction") == "top3") {
                        var a=0f; var b=0f; var c=0f
                        for (j in 0 until grid*grid) {
                            val v=maps.get(offset+j)
                            if (v>=a) { c=b; b=a; a=v } else if(v>=b) { c=b; b=v } else if(v>c) c=v
                        }
                        (a+b+c)/3f
                    } else maps.get(offset)
                } else null
                if (gate != null && gate < spec.getDouble("review_threshold")) return emptyList()
                val patch = FloatArray(grid * grid)
                for (i in 0 until labels.length()) {
                    maps.position((start + i) * patch.size)
                    maps.get(patch)
                    findRegions(patch, thresholds.getDouble(i).toFloat(), labels.getString(i), i, found)
                }
                if (gate != null && found.isEmpty()) {
                    if (spec.optString("review_reduction")=="top3") {
                        maps.position(spec.getInt("review_channel")*patch.size)
                        maps.get(patch)
                        findRegions(patch,spec.getDouble("review_threshold").toFloat(),"unclassified surface anomaly",labels.length(),found)
                    }
                    if(found.isEmpty()) found.add(Recognition(labels.length(),"whole-image appearance review",gate,0f,0f,1f,1f))
                }
            }
        }
        return found.sortedByDescending { it.confidence }.take(12)
    }

    private fun findRegions(map: FloatArray, threshold: Float, label: String, classId: Int, output: MutableList<Recognition>) {
        val queue = IntArray(map.size)
        for (seed in map.indices) {
            if (map[seed] < threshold) continue
            var head = 0
            var count = 0
            var peak = 0f
            var xMin = grid
            var yMin = grid
            var xMax = 0
            var yMax = 0
            fun add(index: Int) {
                if (map[index] >= threshold) {
                    peak = maxOf(peak, map[index])
                    map[index] = -1f
                    queue[count++] = index
                }
            }
            add(seed)
            while (head < count) {
                val cell = queue[head++]
                val x = cell % grid
                val y = cell / grid
                xMin = minOf(xMin, x); xMax = maxOf(xMax, x)
                yMin = minOf(yMin, y); yMax = maxOf(yMax, y)
                if (x > 0) add(cell - 1)
                if (x + 1 < grid) add(cell + 1)
                if (y > 0) add(cell - grid)
                if (y + 1 < grid) add(cell + grid)
            }
            if (count >= 2) output.add(Recognition(classId, label, peak,
                xMin / grid.toFloat(), yMin / grid.toFloat(), (xMax + 1) / grid.toFloat(), (yMax + 1) / grid.toFloat()))
        }
    }

    override fun close() = session.close()
}
