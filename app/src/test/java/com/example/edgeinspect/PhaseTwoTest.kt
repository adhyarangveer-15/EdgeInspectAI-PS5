package com.example.edgeinspect

import org.junit.Assert.*
import org.junit.Test

class PhaseTwoTest {
    @Test fun thermalSkippingAndRecovery() {
        val c=ThermalCadence()
        assertTrue(c.accept(100,0))
        assertFalse(c.accept(200,3))
        assertTrue(c.accept(501,3))
        assertFalse(c.accept(550,0))
        assertEquals(400L,c.intervalMs)
        assertTrue(c.accept(10502,0))
        assertEquals(0L,c.intervalMs)
        assertTrue(c.accept(10503,0))
    }
    @Test fun criticalContainmentFollowsTheMeaningWhenChoicesSwap() {
        val s=InspectionSop.retrieve("packaging","broken wall")
        val hit=listOf(Recognition(0,"broken wall",.9f,.1f,.2f,.3f,.4f))
        assertTrue(s.selected("A",hit,"CRITICAL",true).first)
        assertFalse(s.selected("B",hit,"CRITICAL",true).first)
        assertTrue(s.selected("B",hit,"CRITICAL",false).first)
        assertTrue(s.selectedAction("YES",hit,"CRITICAL").first)
        assertFalse(s.selectedAction("NO",hit,"CRITICAL").first)
        assertFalse(s.selectedAction("YES",hit,"MAJOR").first)
        assertTrue(s.selectedAction("NO",hit,"MAJOR").first)
        assertEquals("", s.agreedChoice("No","Yes"))
        assertEquals("Yes", s.agreedChoice("Yes","YES."))
        assertNull(s.semanticChoice("HOLD and release"))
        assertNotEquals(s.prompt(hit,"CRITICAL",true), s.prompt(hit,"CRITICAL",false))
        assertTrue(s.prompt(hit,"CRITICAL",true).contains("10,20,30,40"))
    }
}
