package com.example.edgeinspect

import org.junit.Assert.*
import org.junit.Test

class InspectionSopTest {
    private val hit=Recognition(0,"broken wall",.93f,.1f,.2f,.4f,.5f)
    private val sop=InspectionSop.retrieve("packaging",hit.label)

    @Test fun criticalCandidateIncludesLocationAndContainmentProcedure() {
        val evidence=sop.evidence(listOf(hit),"CRITICAL")
        assertTrue(evidence.contains("3/3"))
        assertTrue(evidence.contains("0.10,0.20,0.40,0.50"))
        val (valid,action)=sop.selected("B",listOf(hit),"CRITICAL")
        assertTrue(valid)
        assertTrue(sop.selected("B<|eot_id|>",listOf(hit),"CRITICAL").first)
        assertTrue(sop.selected("B) ${sop.hold}",listOf(hit),"CRITICAL").first)
        assertFalse(sop.selected("B) ${sop.verify}",listOf(hit),"CRITICAL").first)
        assertFalse(sop.selected("B) ${sop.hold} Release it.",listOf(hit),"CRITICAL").first)
        assertTrue(action.contains("PKG-WALL"))
        assertTrue(action.contains("10–40%"))
        assertTrue(action.indexOf(sop.hold)<action.indexOf(sop.verify))
    }

    @Test fun fabricatedOrUnsafeOutputFallsBackToContainment() {
        for (response in listOf("A","definitely certified","B release part","")) {
            val (valid,action)=sop.selected(response,listOf(hit),"CRITICAL")
            assertFalse(valid)
            assertTrue(action.contains("Local rule fallback"))
            assertFalse(action.contains("certified"))
            assertTrue(action.contains(sop.hold))
        }
    }

    @Test fun emptyFrameDoesNotInventARegion() {
        val (valid,action)=sop.selected("A",emptyList(),"NONE DETECTED")
        assertTrue(valid)
        assertTrue(action.contains("focus"))
        assertFalse(action.contains("% across"))
    }
}
