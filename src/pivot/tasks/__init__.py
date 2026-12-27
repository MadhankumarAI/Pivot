from pivot.tasks import hedge, plan_task, replan, scenario_task, toolcalls

BUILDERS = {
    "plan": plan_task.build,
    "replan": replan.build,
    "hedge": hedge.build,
    "tools": toolcalls.build,
    "scenario": scenario_task.build,
}

__all__ = ["BUILDERS"]
