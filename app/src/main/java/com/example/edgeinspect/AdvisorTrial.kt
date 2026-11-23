package com.example.edgeinspect

import org.json.JSONArray
import org.json.JSONObject
import java.io.File
import kotlin.random.Random

/** Matched order pairs with an independently declared semantic first action. Debug entry point only. */
object AdvisorTrial {
    private data class Case(val domain:String,val label:String?,val priority:String,val expected:String)
    fun run(advisor:ExecuTorchLlamaAdvisor,output:File) {
        val cases=listOf(Case("PCB","missing_hole","CRITICAL","hold"),Case("STEEL","scratches","MAJOR","verify"),
            Case("textile",null,"NONE DETECTED","verify"),Case("packaging","broken wall","CRITICAL","hold"),
            Case("automotive","bent","MAJOR","verify"),Case("pharma",null,"NONE DETECTED","verify"))
        val trials=cases.flatMap { listOf(it to false,it to true) }.shuffled(Random(739))
        val rows=JSONArray()
        for((case,rev) in trials) {
            val hits=case.label?.let { listOf(Recognition(0,it,.93f,.1f,.2f,.4f,.5f)) } ?: emptyList()
            val sop=InspectionSop.retrieve(case.domain,case.label)
            val prompt=sop.prompt(hits,case.priority,rev)
            advisor.generatePair(prompt,sop.prompt(hits,case.priority,!rev),sop,3,{ raw,ttft,total,_,stats ->
                val (accepted,action)=sop.selectedAction(raw,hits,case.priority)
                val semantic=sop.semanticChoice(raw) ?: "invalid"
                rows.put(JSONObject().put("case",case.domain).put("priority",case.priority).put("reverse",rev)
                    .put("expected",case.expected).put("semantic",semantic).put("accepted",accepted)
                    .put("correct",accepted && semantic==case.expected).put("pair",JSONObject(stats)).put("raw",raw).put("action",action)
                    .put("ttft_ms",ttft).put("total_ms",total).put("native_stats",stats))
            },{ throw IllegalStateException(it) })
        }
        require(rows.length()==12)
        output.writeText(rows.toString(2))
    }
}

