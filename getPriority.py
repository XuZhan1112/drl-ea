def getPriority_NichSA(env, server, func_SA):
    score = []

    for job in server.wait_list:
        QLEN = len(server.wait_list)
        QWL = sum(job.workload for job in server.wait_list)

        UT = job.data_up / server.bandwidth
        DT = job.data_down / server.bandwidth
        PT = job.workload / server.pa
        TQT = QWL / server.pa
        WWT = env.current_time - env.workflows[job.workflow_id].arrivalTime
        TWT = env.current_time - job.arrivalTime
        TDD = env.workflows[job.workflow_id].deadline - env.current_time

        ect, dtr = env.workflows[job.workflow_id].getEstimatedCompletionTimeAndDelayedJobRate(env)
        SLK = env.workflows[job.workflow_id].deadline - ect

        RTC = len([job for job in env.workflows[job.workflow_id].jobs if job.state != "已完成"])

        RTW = sum(job.workload for job in env.workflows[job.workflow_id].jobs if job.state != "已完成")

        TWL = sum(job.workload for job in env.workflows[job.workflow_id].jobs)
        EDTR = dtr

        result_SA = func_SA(QLEN, QWL, UT, DT, PT, TQT, WWT, TWT, TDD, SLK, RTC, RTW, TWL, EDTR)
        score.append(result_SA)

    index = score.index(max(score))
    return server.wait_list[index]
