package com.example.edgeinspect

import android.graphics.Bitmap
import android.graphics.BitmapFactory
import android.graphics.Color
import android.graphics.Rect
import android.net.Uri
import androidx.exifinterface.media.ExifInterface
import androidx.test.platform.app.InstrumentationRegistry
import java.io.File
import org.junit.Assert.*
import org.junit.Test

class InspectionPixelsTest {
    private val context get() = InstrumentationRegistry.getInstrumentation().targetContext

    @Test fun croppedRotatedFrameClampsBoundsAndPreservesColor() {
        val b = Bitmap.createBitmap(4, 2, Bitmap.Config.ARGB_8888)
        b.setPixel(1, 0, Color.RED)
        b.setPixel(2, 1, Color.BLUE)
        val frame = orientedFrame(b, Rect(1, 0, 3, 2), 90)
        assertEquals(2, frame.width)
        assertEquals(Color.RED, frame.getPixel(1, 0))
        assertEquals(Color.BLUE, frame.getPixel(0, 1))
        val clamped = orientedFrame(b, Rect(-2, -1, 10, 10), 0)
        assertEquals(4, clamped.width)
        assertEquals(2, clamped.height)
    }

    @Test fun sparseSingleLineBlankSheetRequiresRecapture() {
        val image = Bitmap.createBitmap(256, 256, Bitmap.Config.ARGB_8888)
        image.eraseColor(Color.WHITE)
        for (x in 0 until 256) image.setPixel(x, 254, Color.rgb(180, 180, 180))
        val px = IntArray(256 * 256)
        image.getPixels(px, 0, 256, 0, 0, 256, 256)
        assertFalse(hasSurfaceDetail(px, 256))
    }

    @Test fun exifUploadMatchesRotatedCameraPixels() {
        val b = Bitmap.createBitmap(48, 32, Bitmap.Config.ARGB_8888)
        for (y in 0 until b.height) for (x in 0 until b.width) {
            b.setPixel(x,y,if (x < 20) Color.RED else Color.BLUE)
        }
        val f = File.createTempFile("orientation-", ".jpg", context.cacheDir)
        try {
            f.outputStream().use { b.compress(Bitmap.CompressFormat.JPEG, 95, it) }
            val raw = BitmapFactory.decodeFile(f.path)
            ExifInterface(f.path).apply {
                setAttribute(ExifInterface.TAG_ORIENTATION, ExifInterface.ORIENTATION_ROTATE_90.toString())
                saveAttributes()
            }
            val upload = requireNotNull(decodeInspectionImage(context.contentResolver,Uri.fromFile(f)))
            val frame = orientedFrame(raw,Rect(0,0,48,32),90)
            assertTrue(upload.sameAs(frame))
            ExifInterface(f.path).apply {
                setAttribute(ExifInterface.TAG_ORIENTATION, ExifInterface.ORIENTATION_FLIP_HORIZONTAL.toString())
                saveAttributes()
            }
            val mirror = requireNotNull(decodeInspectionImage(context.contentResolver,Uri.fromFile(f)))
            assertEquals(raw.getPixel(2,2),mirror.getPixel(45,2))
        } finally {
            f.delete()
        }
    }

    @Test fun areaResizeAveragesFractionalPixelFootprints() {
        val image = Bitmap.createBitmap(3,3,Bitmap.Config.ARGB_8888)
        image.eraseColor(Color.BLACK)
        for (y in 0..2) image.setPixel(1,y,Color.WHITE)
        val out = IntArray(4)
        areaPixels(image,2,out)
        assertTrue(out.all { Color.red(it) == 85 && Color.green(it) == 85 && Color.blue(it) == 85 })
    }

    @Test fun uniformSheetRequiresRecapture() {
        val image = Bitmap.createBitmap(301,257,Bitmap.Config.ARGB_8888)
        image.eraseColor(Color.WHITE)
        SurfaceDetector(context).use { model ->
            for (domain in listOf("textile","packaging","automotive","pharma")) {
                val error = runCatching { model.detect(image,domain) }.exceptionOrNull()
                assertTrue(error?.message.orEmpty().contains("Reframe"))
            }
        }
    }
}
