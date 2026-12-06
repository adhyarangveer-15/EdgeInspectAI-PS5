package com.example.edgeinspect

import org.junit.Assert.assertFalse
import org.junit.Assert.assertTrue
import org.junit.Test

class SurfaceResizeTest {

    @Test
    fun uniformFrameLacksSurfaceDetail() {
        val pixels = IntArray(256 * 256) { 0xFF7F7F7F.toInt() }
        assertFalse(hasSurfaceDetail(pixels, 256))
    }

    @Test
    fun singleEdgeBlankSheetStillRequiresRecapture() {
        val size = 256
        val pixels = IntArray(size * size) { 0xFFD8D8D8.toInt() }
        // Paint one horizontal line step (<= 512 edges, below 256*256/64 = 1024 threshold)
        for (x in 0 until size) {
            pixels[10 * size + x] = 0xFFB0B0B0.toInt()
        }
        assertFalse(hasSurfaceDetail(pixels, size))
    }

    @Test
    fun realStructuredPatternPassesSurfaceDetail() {
        val size = 256
        val pixels = IntArray(size * size) { idx ->
            val y = idx / size
            val x = idx % size
            val v = if (((x / 4) + (y / 4)) % 2 == 0) 0xFFE0E0E0.toInt() else 0xFFA0A0A0.toInt()
            v
        }
        assertTrue(hasSurfaceDetail(pixels, size))
    }
}
