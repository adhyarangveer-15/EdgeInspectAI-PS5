package com.example.edgeinspect

import org.junit.Assert.*
import org.junit.Test

class LivePartGateTest {
    private val blank = IntArray(1024) { 180 }
    private val part = IntArray(1024) { if(it%32 in 8..22 && it/32 in 8..22) 60 else 180 }
    private val hit = Recognition(0,"scratch",.9f,.3f,.3f,.55f,.55f)

    @Test fun requiresCalibrationAndRejectsUniformExposureChanges() {
        val gate = LivePartGate()
        assertFalse(gate.hasPart(part))
        gate.calibrate(blank)
        assertFalse(gate.hasPart(IntArray(1024) { 135 }))
        assertTrue(gate.hasPart(part))
    }

    @Test fun sameLabelAndPositionMustPersistAndEmptyClearsHistory() {
        val gate = LivePartGate()
        gate.calibrate(blank)
        assertTrue(gate.hasPart(part))
        repeat(2) { assertTrue(gate.confirmed(listOf(hit,hit)).isEmpty()) }
        assertTrue(gate.confirmed(listOf(hit)).isNotEmpty())
        assertTrue(gate.confirmed(listOf(hit.copy(label="crack"))).isEmpty())
        assertFalse(gate.hasPart(blank))
        assertTrue(gate.hasPart(part))
        assertTrue(gate.confirmed(listOf(hit)).isEmpty())
    }

    @Test fun provisionalBoxesRemainVisibleAndSingleFrameModeCanAlertImmediately() {
        val gate = LivePartGate()
        gate.calibrate(blank)
        assertTrue(gate.hasPart(part))
        assertTrue(gate.confirmed(listOf(hit)).isEmpty())
        assertEquals(listOf(hit), gate.provisional())
        assertEquals(listOf(hit), gate.confirmed(listOf(hit), smooth = false))
        assertTrue(gate.provisional().isEmpty())
        assertFalse(gate.hasPart(blank))
        assertTrue(gate.provisional().isEmpty())
    }

    @Test fun ignoresBoxesOutsideForegroundAndResetsAfterMiss() {
        val gate = LivePartGate()
        gate.calibrate(blank)
        gate.hasPart(part)
        val outside = hit.copy(x1=0f,y1=0f,x2=.1f,y2=.1f)
        repeat(4) { assertTrue(gate.confirmed(listOf(outside)).isEmpty()) }
        repeat(2) { gate.confirmed(listOf(hit)) }; gate.confirmed(emptyList())
        assertTrue(gate.confirmed(listOf(hit)).isEmpty())
    }
}
