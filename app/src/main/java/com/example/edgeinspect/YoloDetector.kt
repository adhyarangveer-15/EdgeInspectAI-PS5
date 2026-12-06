package com.example.edgeinspect

import android.content.Context
import android.graphics.Bitmap
import android.graphics.Canvas
import android.graphics.Paint
import android.graphics.Rect
import android.util.Log
import ai.onnxruntime.OnnxTensor
import ai.onnxruntime.OrtEnvironment
import ai.onnxruntime.OrtSession
import java.nio.ByteBuffer
import java.nio.ByteOrder
import java.nio.FloatBuffer
import kotlin.math.max
import kotlin.math.min
import kotlin.math.roundToInt

data class Recognition(
    val classId: Int,
    val label: String,
    val confidence: Float,
    val x1: Float,
    val y1: Float,
    val x2: Float,
    val y2: Float
)

enum class YoloModel(val asset: String, val title: String, val labels: List<String>) {
    PCB("best.onnx", "PCB YOLO", listOf("mouse_bite", "spur", "missing_hole", "short", "open_circuit", "spurious_copper")),
    STEEL("steel_neu.onnx", "Steel surface YOLOv8n", listOf("crazing", "inclusion", "patches", "pitted_surface", "rolled-in_scale", "scratches"))
}

class YoloDetector(private val context: Context, model: YoloModel = YoloModel.PCB, private val detailed: Boolean = false,
                   private val engine: VisionEngine = VisionEngine.CPU, private val profile: Boolean = false,
                   quantizedPcb: Boolean = false, transferPcb: Boolean = false) : AutoCloseable {
    val labels = model.labels

    private val ortEnv: OrtEnvironment = OrtEnvironment.getEnvironment()
    private var session: VisionSession? = null
    private var mobile: MobileYolo? = null
    private val asset: String
    private var tryMobile = engine == VisionEngine.GPU || engine == VisionEngine.NNAPI
    var runtimeDescription: String = "ONNX Runtime CPU"
        private set
    private val inputSize = if (detailed) 640 else 320
    private val inputBitmap = Bitmap.createBitmap(inputSize, inputSize, Bitmap.Config.ARGB_8888)
    private val inputCanvas = Canvas(inputBitmap)
    private val resizePaint = Paint(Paint.FILTER_BITMAP_FLAG)
    private val inputPixels = IntArray(inputSize * inputSize)
    private val inputBuffer = ByteBuffer
        .allocateDirect(3 * inputSize * inputSize * 4)
        .order(ByteOrder.nativeOrder())
        .asFloatBuffer()
    private val inputShape = longArrayOf(1, 3, inputSize.toLong(), inputSize.toLong())

    init {
        asset = when {
            transferPcb -> "pcb_transfer.onnx"
            model == YoloModel.PCB && detailed && quantizedPcb -> "pcb_detail_int8.onnx"
            model == YoloModel.PCB && !detailed -> "pcb_fast.onnx"
            model == YoloModel.STEEL && detailed -> "steel_detail.onnx"
            else -> model.asset
        }
        if (!tryMobile) openOrt(engine) else runtimeDescription = "${engine.title} · ${inputSize}px"
    }

    private fun openOrt(provider: VisionEngine) {
        val opened = provider.open(context, asset, profile)
        session = opened
        runtimeDescription = "${opened.engine.title} · ${if (asset == "pcb_detail_int8.onnx") "INT8 QDQ · " else ""}${inputSize}px"
    }

    fun detect(bitmap: Bitmap, confThreshold: Float = 0.35f, iouThreshold: Float = 0.50f,
               capture: ((String, FloatBuffer) -> Unit)? = null): List<Recognition> {
        // Match the evaluation pipeline: preserve aspect ratio and pad with YOLO's 114 gray.
        val scale = min(inputSize.toFloat() / bitmap.width, inputSize.toFloat() / bitmap.height)
        val resizedWidth = (bitmap.width * scale).roundToInt().coerceIn(1, inputSize)
        val resizedHeight = (bitmap.height * scale).roundToInt().coerceIn(1, inputSize)
        val padLeft = (inputSize - resizedWidth) / 2
        val padTop = (inputSize - resizedHeight) / 2
        inputCanvas.drawColor(android.graphics.Color.rgb(114, 114, 114))
        inputCanvas.drawBitmap(
            bitmap,
            null,
            Rect(padLeft, padTop, padLeft + resizedWidth, padTop + resizedHeight),
            resizePaint
        )
        inputBitmap.getPixels(inputPixels, 0, inputSize, 0, 0, inputSize, inputSize)

        if (tryMobile) {
            try {
                // GPU delegates must be created, invoked and closed on the analyzer thread.
                val mobileAsset = if (asset == "pcb_detail_int8.onnx") "best.tflite" else asset.replace(".onnx", ".tflite")
                val model = mobile ?: MobileYolo(context, mobileAsset, inputSize, engine).also { mobile = it }
                val hits = model.detect(inputPixels, labels, confThreshold, padLeft, padTop, resizedWidth, resizedHeight, capture)
                runtimeDescription = "LiteRT ${engine.name} · FP32 weights · ${inputSize}px"
                return applyNms(hits, iouThreshold)
            } catch (e: Exception) {
                Log.w("EdgeInspect", "Mobile delegate rejected $asset", e)
            } catch (e: LinkageError) {
                Log.w("EdgeInspect", "Mobile delegate unavailable for $asset", e)
            }
            mobile?.close()
            mobile = null
            tryMobile = false
            openOrt(VisionEngine.XNNPACK)
        }
        // Reuse the planar input buffer and pixel array across serial camera inferences.
        inputBuffer.clear()
        val channelStride = inputSize * inputSize
        for (i in inputPixels.indices) {
            val pixel = inputPixels[i]
            val r = ((pixel shr 16) and 0xFF) / 255.0f
            val g = ((pixel shr 8) and 0xFF) / 255.0f
            val b = (pixel and 0xFF) / 255.0f

            inputBuffer.put(i, r)
            inputBuffer.put(channelStride + i, g)
            inputBuffer.put(channelStride * 2 + i, b)
        }
        inputBuffer.rewind()

        capture?.invoke("input-nchw", inputBuffer.duplicate())
        val inputTensor = OnnxTensor.createTensor(
            ortEnv, inputBuffer, inputShape
        )
        val data = inputTensor.use { tensor ->
            requireNotNull(session).handle.run(mapOf("images" to tensor)).use { result ->
                val output = result[0] as OnnxTensor
                val shape = output.info.shape
                require(shape.size == 3 && shape[0] == 1L && shape[1] == (4 + labels.size).toLong())
                val buffer = output.floatBuffer
                capture?.invoke("output", buffer.duplicate())
                Array(shape[1].toInt()) { FloatArray(shape[2].toInt()).also { buffer.get(it) } }
            }
        }
        // 4. Parse YOLOv8 bounding boxes & class probabilities
        val rawDetections = mutableListOf<Recognition>()
        for (anchor in data[0].indices) {
            var maxScore = 0.0f
            var maxClassId = -1
            for (c in labels.indices) {
                val score = data[4 + c][anchor]
                if (score > maxScore) {
                    maxScore = score
                    maxClassId = c
                }
            }

            if (maxScore >= confThreshold) {
                val cx = data[0][anchor]
                val cy = data[1][anchor]
                val w = data[2][anchor]
                val h = data[3][anchor]

                val x1 = ((cx - w / 2f - padLeft) / resizedWidth).coerceIn(0f, 1f)
                val y1 = ((cy - h / 2f - padTop) / resizedHeight).coerceIn(0f, 1f)
                val x2 = ((cx + w / 2f - padLeft) / resizedWidth).coerceIn(0f, 1f)
                val y2 = ((cy + h / 2f - padTop) / resizedHeight).coerceIn(0f, 1f)

                if (x2 > x1 && y2 > y1) {
                    rawDetections.add(
                        Recognition(maxClassId, labels[maxClassId], maxScore, x1, y1, x2, y2)
                    )
                }
            }
        }


        // 5. Apply Non-Maximum Suppression (NMS)
        return applyNms(rawDetections, iouThreshold)
    }

    override fun close() {
        mobile?.close()
        session?.close()
        inputBitmap.recycle()
    }

    fun applyNms(boxes: List<Recognition>, iouThreshold: Float): List<Recognition> {
        val sorted = boxes.sortedByDescending { it.confidence }.toMutableList()
        val selected = mutableListOf<Recognition>()

        while (sorted.isNotEmpty()) {
            val first = sorted.removeAt(0)
            selected.add(first)

            sorted.removeAll { other ->
                first.classId == other.classId && computeIoU(first, other) >= iouThreshold
            }
        }
        return selected
    }

    private fun computeIoU(a: Recognition, b: Recognition): Float {
        val xA = max(a.x1, b.x1)
        val yA = max(a.y1, b.y1)
        val xB = min(a.x2, b.x2)
        val yB = min(a.y2, b.y2)

        val intersection = max(0f, xB - xA) * max(0f, yB - yA)
        val areaA = (a.x2 - a.x1) * (a.y2 - a.y1)
        val areaB = (b.x2 - b.x1) * (b.y2 - b.y1)
        val union = areaA + areaB - intersection
        return if (union > 0) intersection / union else 0f
    }
}
