package com.example.edgeinspect

import android.content.Context
import android.os.Build
import org.tensorflow.lite.Interpreter
import org.tensorflow.lite.gpu.GpuDelegate
import org.tensorflow.lite.nnapi.NnApiDelegate
import java.nio.ByteBuffer
import java.nio.ByteOrder
import kotlin.math.exp
import kotlin.math.ln

/** Run the trained convolutional heads on a mobile delegate and decode the three grids on CPU. */
internal class MobileYolo(context: Context, asset: String, private val size: Int, engine: VisionEngine) : AutoCloseable {
    private fun floats(count: Int) = ByteBuffer.allocateDirect(count * 4).order(ByteOrder.nativeOrder())
    private val model = context.assets.open(asset).use { stream ->
        val bytes = stream.readBytes()
        ByteBuffer.allocateDirect(bytes.size).order(ByteOrder.nativeOrder()).apply { put(bytes); rewind() }
    }
    private val input = floats(size * size * 3)
    private val delegate = when (engine) {
        VisionEngine.GPU -> GpuDelegate()
        VisionEngine.NNAPI -> {
            require(Build.VERSION.SDK_INT >= 29)
            NnApiDelegate(NnApiDelegate.Options().setUseNnapiCpu(false).setAllowFp16(true))
        }
        else -> error("Expected a mobile delegate")
    }
    private val interpreter = try {
        Interpreter(model, Interpreter.Options().setNumThreads(2).addDelegate(delegate))
    } catch (error: Throwable) {
        delegate.close()
        throw error
    }

    private data class Grid(val width: Int, val data: ByteBuffer)
    private val grids: List<Grid>
    init {
        try {
            require(interpreter.getInputTensor(0).dataType() == org.tensorflow.lite.DataType.FLOAT32)
            require(interpreter.getInputTensor(0).shape().contentEquals(intArrayOf(1, size, size, 3)))
            grids = (0 until interpreter.outputTensorCount).map { index ->
                require(interpreter.getOutputTensor(index).dataType() == org.tensorflow.lite.DataType.FLOAT32)
                val shape = interpreter.getOutputTensor(index).shape()
                require(shape.size == 4 && shape[0] == 1 && shape[1] == shape[2] && shape[3] == 70)
                Grid(shape[1], floats(shape[1] * shape[2] * 70))
            }
            require(grids.map { size / it.width }.sorted() == listOf(8, 16, 32))
        } catch (error: Throwable) {
            close()
            throw error
        }
    }
    private val outputs = grids.indices.associateWith { grids[it].data as Any }

    fun detect(pixels: IntArray, labels: List<String>, threshold: Float,
               left: Int, top: Int, width: Int, height: Int, capture: ((String, java.nio.FloatBuffer) -> Unit)? = null): List<Recognition> {
        input.rewind()
        for (pixel in pixels) {
            input.putFloat(((pixel shr 16) and 255) / 255f)
            input.putFloat(((pixel shr 8) and 255) / 255f)
            input.putFloat((pixel and 255) / 255f)
        }
        input.rewind()
        grids.forEach { it.data.rewind() }
        capture?.invoke("input-nhwc", input.asFloatBuffer())
        interpreter.runForMultipleInputsOutputs(arrayOf(input), outputs)
        val detections = mutableListOf<Recognition>()
        val cutoff = ln(threshold / (1f - threshold))
        for ((grid, data) in grids) {
            val stride = size.toFloat() / grid
            data.rewind()
            val scores = data.asFloatBuffer()
            capture?.invoke("grid-$grid", scores.duplicate())
            for (cell in 0 until grid * grid) {
                val start = cell * 70
                val label = labels.indices.maxBy { scores[start + 64 + it] }
                val logit = scores[start + 64 + label]
                if (logit < cutoff) continue
                fun distance(side: Int): Float {
                    val offset = start + side * 16
                    val peak = (0 until 16).maxOf { scores[offset + it] }
                    var sum = 0f
                    var total = 0f
                    for (bin in 0 until 16) {
                        val weight = exp(scores[offset + bin] - peak)
                        sum += weight
                        total += bin * weight
                    }
                    return total / sum
                }
                val x = cell % grid + .5f
                val y = cell / grid + .5f
                val x1 = (((x-distance(0))*stride-left)/width).coerceIn(0f,1f)
                val y1 = (((y-distance(1))*stride-top)/height).coerceIn(0f,1f)
                val x2 = (((x+distance(2))*stride-left)/width).coerceIn(0f,1f)
                val y2 = (((y+distance(3))*stride-top)/height).coerceIn(0f,1f)
                if (x2>x1 && y2>y1) detections += Recognition(label, labels[label], 1f/(1f+exp(-logit)), x1,y1,x2,y2)
            }
        }
        return detections
    }

    override fun close() {
        try { interpreter.close() } finally { delegate.close() }
    }
}
