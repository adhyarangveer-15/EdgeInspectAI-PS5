package com.example.edgeinspect

import ai.onnxruntime.OrtEnvironment
import ai.onnxruntime.OrtSession
import android.content.Context
import android.util.Log

enum class VisionEngine(val title: String) {
    CPU("ORT CPU"), XNNPACK("XNNPACK + CPU"), NNAPI("Android NNAPI"), GPU("Android GPU");

    fun open(context: Context, asset: String, profile: Boolean = false): VisionSession {
        if (this == GPU) return XNNPACK.open(context, asset, profile)
        val env = OrtEnvironment.getEnvironment()
        val bytes = context.assets.open(asset).use { it.readBytes() }
        fun session(engine: VisionEngine) = OrtSession.SessionOptions().use { options ->
            options.setOptimizationLevel(OrtSession.SessionOptions.OptLevel.ALL_OPT)
            options.addConfigEntry("session.intra_op.allow_spinning", "0")
            options.setIntraOpNumThreads(if (engine == XNNPACK) 1 else 4)
            if (engine == XNNPACK) options.addXnnpack(mapOf("intra_op_num_threads" to "4"))
            if (engine == NNAPI) {
                if(android.os.Build.VERSION.SDK_INT<29) throw ai.onnxruntime.OrtException("NNAPI non-CPU benchmark needs API 29")
                options.addNnapi(java.util.EnumSet.of(ai.onnxruntime.providers.NNAPIFlags.CPU_DISABLED, ai.onnxruntime.providers.NNAPIFlags.USE_FP16))
            }
            if (profile) options.enableProfiling(java.io.File(context.filesDir, "operator-trace").absolutePath)
            VisionSession(env.createSession(bytes, options), engine, profile)
        }
        return try { session(this) } catch (error: ai.onnxruntime.OrtException) {
            if (this == CPU || profile) throw error
            Log.w("EdgeInspect", "$name initialization failed for $asset.", error)
            if (this == NNAPI) XNNPACK.open(context, asset) else session(CPU)
        }
    }
}

class VisionSession(val handle: OrtSession, val engine: VisionEngine, private val profiling: Boolean) : AutoCloseable {
    override fun close() {
        try { if (profiling) Log.i("EdgeInspectTrace", handle.endProfiling()) }
        finally { handle.close() }
    }
}

