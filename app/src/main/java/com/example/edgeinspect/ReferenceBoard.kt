package com.example.edgeinspect

import android.content.Context
import android.graphics.Bitmap
import ai.onnxruntime.OnnxTensor
import ai.onnxruntime.OrtEnvironment
import java.nio.FloatBuffer
import kotlin.math.exp

/** Compare registered, binarized line scans of the same board artwork. */
internal class ReferenceBoard(context: Context) : AutoCloseable {
    private val size = 640
    private val env = OrtEnvironment.getEnvironment()
    private val session = VisionEngine.CPU.open(context, "pcb_reference.onnx")
    private val labels = YoloModel.PCB.labels + "pin hole"
    private data class Box(val x: Int, val y: Int, val r: Int, val b: Int)

    private fun binary(bitmap: Bitmap): IntArray {
        require(bitmap.width == size && bitmap.height == size) { "Choose two registered 640 × 640 binary line scans." }
        val pixels = IntArray(size * size)
        bitmap.getPixels(pixels,0,size,0,0,size,size)
        val hist = IntArray(256)
        var totalSum = 0L
        for (i in pixels.indices) {
            val rgb = pixels[i]
            val gray = (77*((rgb ushr 16) and 255)+150*((rgb ushr 8) and 255)+29*(rgb and 255)) ushr 8
            pixels[i] = gray
            hist[gray]++
            totalSum += gray
        }
        val n = pixels.size.toDouble()
        var wB = 0
        var sumB = 0L
        var maxVar = -1.0
        var mu0Best = 0.0
        var mu1Best = 0.0
        for (t in 0..255) {
            wB += hist[t]
            if (wB == 0) continue
            val wF = pixels.size - wB
            if (wF == 0) break
            sumB += t.toLong() * hist[t]
            val mB = sumB / wB.toDouble()
            val mF = (totalSum - sumB) / wF.toDouble()
            val between = (wB.toDouble() / n) * (wF.toDouble() / n) * (mB - mF) * (mB - mF)
            if (between > maxVar) {
                maxVar = between
                mu0Best = mB
                mu1Best = mF
            }
        }
        val span = mu1Best - mu0Best
        val cutoff = ((mu0Best + mu1Best) * 0.5).toInt()
        val bandLow = (mu0Best + span * 0.25).toInt()
        val bandHigh = (mu1Best - span * 0.25).toInt()
        var extremes = 0
        var whites = 0
        for (i in pixels.indices) {
            val g = pixels[i]
            if (g <= bandLow || g >= bandHigh) extremes++
            pixels[i] = if (g >= cutoff) 1 else 0
            whites += pixels[i]
        }
        require(span >= 80.0 && extremes >= pixels.size * 0.9 && whites in pixels.size / 20..pixels.size * 19 / 20) {
            "This comparison needs a high-contrast binary scan with visible copper and background."
        }
        return pixels
    }

    // Integral images implement a square five-pixel dilation around each pixel.
    private fun dilated(bits: IntArray): IntArray {
        val stride = size+1
        val sums = IntArray(stride * stride)
        for (y in 0 until size) {
            var row=0
            for (x in 0 until size) {
                row+=bits[y*size+x]
                sums[(y+1)*stride+x+1]=sums[y*stride+x+1]+row
            }
        }
        return IntArray(bits.size) { i ->
            val x=i%size; val y=i/size
            val l=(x-2).coerceAtLeast(0); val r=(x+3).coerceAtMost(size)
            val t=(y-2).coerceAtLeast(0)*stride; val b=(y+3).coerceAtMost(size)*stride
            if (sums[b+r]-sums[b+l]-sums[t+r]+sums[t+l]>0) 1 else 0
        }
    }

    private fun boxes(test: IntArray, ref: IntArray): List<Box> {
        val a=dilated(test); val b=dilated(ref)
        val mask=dilated(IntArray(a.size) { (test[it] and (1-b[it])) or (ref[it] and (1-a[it])) })
        val queue=IntArray(mask.size)
        val regions=mutableListOf<Box>()
        for (seed in mask.indices) {
            if (mask[seed]==0) continue
            var head=0; var tail=1
            queue[0]=seed; mask[seed]=0
            var left=size; var top=size; var right=0; var bottom=0
            while (head<tail) {
                val p=queue[head++]; val x=p%size; val y=p/size
                left=minOf(left,x); right=maxOf(right,x); top=minOf(top,y); bottom=maxOf(bottom,y)
                for (ny in maxOf(0,y-1)..minOf(size-1,y+1)) for (nx in maxOf(0,x-1)..minOf(size-1,x+1)) {
                    val n = ny*size+nx
                    if(mask[n]!=0) { mask[n]=0; queue[tail++]=n }
                }
            }
            if (tail>=36 && maxOf(right-left+1,bottom-top+1)<=160)
                regions += Box(maxOf(0,left-1),maxOf(0,top-1),minOf(size,right+2),minOf(size,bottom+2))
        }
        return regions
    }

    fun detect(image:Bitmap, reference:Bitmap): List<Recognition> {
        val test=binary(image); val ref=binary(reference)
        require(test.indices.count { test[it]!=ref[it] } <= test.size*.1) {
            "Reference mismatch. Check board artwork, polarity, crop and alignment."
        }
        val regions=boxes(test,ref)
        require(regions.size<=256) { "Too many changed regions. Check reference alignment." }
        if(regions.isEmpty()) return emptyList()
        val input=FloatBuffer.allocate(regions.size*2*32*32)
        for (box in regions) {
            val pad=maxOf(5,maxOf(box.r-box.x,box.b-box.y)/2)
            val x=maxOf(0,box.x-pad); val y=maxOf(0,box.y-pad)
            val w=minOf(size,box.r+pad)-x; val h=minOf(size,box.b+pad)-y
            for (layer in listOf(test,ref)) for (j in 0 until 32) for (i in 0 until 32)
                input.put(layer[(y+j*h/32)*size+x+i*w/32].toFloat())
        }
        input.rewind()
        OnnxTensor.createTensor(env,input,longArrayOf(regions.size.toLong(),2,32,32)).use { tensor ->
            session.handle.run(mapOf("patch" to tensor)).use { outputs ->
                val logits=(outputs[0] as OnnxTensor).floatBuffer
                val offsets=(outputs[1] as OnnxTensor).floatBuffer
                return regions.mapIndexedNotNull { i,box ->
                    val cls=(0..7).maxBy { logits[8*i+it] }
                    if (cls==7 || cls==2) return@mapIndexedNotNull null
                    val peak=logits[8*i+cls]
                    var denom=0f
                    for (k in 0..7) denom+=exp(logits[8*i+k]-peak)
                    val probability=1f/denom
                    if (probability<.45f) return@mapIndexedNotNull null
                    fun coord(base:Int,span:Int,j:Int)=((base+offsets[4*i+j]*span)/size).coerceIn(0f,1f)
                    val w=box.r-box.x; val h=box.b-box.y
                    val l=coord(box.x,w,0); val t=coord(box.y,h,1)
                    val r=coord(box.r,w,2); val b=coord(box.b,h,3)
                    if(r<=l || b<=t) null else Recognition(cls,labels[cls],probability,l,t,r,b)
                }.sortedByDescending { it.confidence }
            }
        }
    }

    override fun close() = session.close()
}
