import copy
import networkx as nx
import itertools
import numpy as np


def get_reward_R(env, job):
    total_bandwidth = 0
    total_pa = 0
    num_servers = len(env.servers)

    for server in env.servers:
        total_bandwidth += server.bandwidth
        total_pa += server.pa

    average_bandwidth = total_bandwidth / num_servers if num_servers > 0 else 0
    average_pa = total_pa / num_servers if num_servers > 0 else 0

    average_time = (job.data_up + job.data_down) / average_bandwidth + job.workload / average_pa

    return -1 * (job.finishTime - job.readyTime - average_time)


def get_reward_S(env, job, server):
    now = env.current_time
    selected_index = server.wait_list.index(job)
    processing_times = [j.workload / server.pa for j in server.wait_list]

    old_p = list(itertools.accumulate(processing_times))

    new_p = [
        old_p[i] + processing_times[selected_index] if i < selected_index else
        processing_times[selected_index] if i == selected_index else
        old_p[i]
        for i in range(len(old_p))
    ]

    total_bandwidth = 0
    total_pa = 0
    num_servers = len(env.servers)
    for s in env.servers:
        total_bandwidth += s.bandwidth
        total_pa += s.pa
    average_bandwidth = total_bandwidth / num_servers if num_servers > 0 else 0
    average_pa = total_pa / num_servers if num_servers > 0 else 0

    workflow_set = set()
    for j in server.wait_list:
        workflow_set.add(env.workflows[j.workflow_id])
    workflow_list = list(workflow_set)

    old_makespan = 0
    for wf in workflow_list:
        eft = [None] * len(wf.jobs)
        topo_order = list(nx.topological_sort(wf.graph))
        for node_id in topo_order:
            j = wf.jobs[node_id]
            if j.finishTime != None:
                eft[node_id] = j.finishTime
            elif j in server.wait_list:
                index = server.wait_list.index(j)
                process_time = old_p[index]
                download_time = job.data_down / server.bandwidth
                eft[node_id] = now + process_time + download_time
            else:
                predecessors = list(wf.graph.predecessors(node_id))
                if predecessors:
                    start_time = None
                    for pre in predecessors:
                        if start_time is None or (eft[pre] is not None and eft[pre] > start_time):
                            start_time = eft[pre]
                else:
                    start_time = wf.arrivalTime
                process_time = job.workload / average_pa
                trans_time = (job.data_down + job.data_up) / average_bandwidth
                eft[node_id] = start_time + process_time + trans_time
        t = max(eft) - wf.arrivalTime
        old_makespan += t

    new_makespan = 0
    for wf in workflow_list:
        eft = [None] * len(wf.jobs)
        topo_order = list(nx.topological_sort(wf.graph))
        for node_id in topo_order:
            j = wf.jobs[node_id]
            if j.finishTime != None:
                eft[node_id] = j.finishTime
            elif j in server.wait_list:
                index = server.wait_list.index(j)
                process_time = new_p[index]
                download_time = job.data_down / server.bandwidth
                eft[node_id] = now + process_time + download_time
            else:
                predecessors = list(wf.graph.predecessors(node_id))
                if predecessors:
                    start_time = None
                    for pre in predecessors:
                        if start_time is None or (eft[pre] is not None and eft[pre] > start_time):
                            start_time = eft[pre]
                else:
                    start_time = wf.arrivalTime
                process_time = job.workload / average_pa
                trans_time = (job.data_down + job.data_up) / average_bandwidth
                eft[node_id] = start_time + process_time + trans_time
        t = max(eft) - wf.arrivalTime
        new_makespan += t

    return old_makespan - new_makespan


def get_reward_S_2(env, job, server):
    return -1 * (env.current_time - job.arrivalTime)


def get_reward_S_3(env, job, server):
    now = env.current_time
    selected_index = server.wait_list.index(job)
    processing_times = [j.workload / server.pa for j in server.wait_list]

    old_p = list(itertools.accumulate(processing_times))

    new_p = [
        old_p[i] + processing_times[selected_index] if i < selected_index else
        processing_times[selected_index] if i == selected_index else
        old_p[i]
        for i in range(len(old_p))
    ]

    workflow_set = set()
    for j in server.wait_list:
        workflow_set.add(env.workflows[j.workflow_id])
    workflow_list = list(workflow_set)

    for i, job in enumerate(server.wait_list):
        job.finishTime = old_p[i] + now + (job.data_down / server.bandwidth)

    old_makespan = 0
    for wf in workflow_list:
        old_makespan += wf.getEstimatedCompletionTime(env)

    for i, job in enumerate(server.wait_list):
        job.finishTime = new_p[i] + now + (job.data_down / server.bandwidth)

    new_makespan = 0
    for wf in workflow_list:
        new_makespan += wf.getEstimatedCompletionTime(env)

    for i, job in enumerate(server.wait_list):
        job.finishTime = None

    reward = (old_makespan - new_makespan) / len(workflow_list)
    return reward


def get_reward_S_4(env, job, server):
    now = env.current_time
    selected_index = server.wait_list.index(job)
    processing_times = [j.workload / server.pa for j in server.wait_list]

    old_p = list(itertools.accumulate(processing_times))

    new_p = [
        old_p[i] + processing_times[selected_index] if i < selected_index else
        processing_times[selected_index] if i == selected_index else
        old_p[i]
        for i in range(len(old_p))
    ]

    wf = env.workflows[job.workflow_id]
    job.finishTime = now + old_p[selected_index] + job.data_down / server.bandwidth
    old_makespan = wf.getEstimatedCompletionTime(env)

    job.finishTime = now + new_p[selected_index] + job.data_down / server.bandwidth
    new_makespan = wf.getEstimatedCompletionTime(env)
    job.finishTime = None

    return old_makespan - new_makespan


def get_reward_S_with_deadline(env, job, server):
    now = env.current_time
    selected_index = server.wait_list.index(job)
    processing_times = [j.workload / server.pa for j in server.wait_list]

    old_p = list(itertools.accumulate(processing_times))

    new_p = [
        old_p[i] + processing_times[selected_index] if i < selected_index else
        processing_times[selected_index] if i == selected_index else
        old_p[i]
        for i in range(len(old_p))
    ]

    workflow_set = set()
    for j in server.wait_list:
        workflow_set.add(env.workflows[j.workflow_id])
    workflow_list = list(workflow_set)

    for i, job in enumerate(server.wait_list):
        job.finishTime = old_p[i] + now + (job.data_down / server.bandwidth)

    old_makespan = 0
    old_tardiness = 0
    for wf in workflow_list:
        ect = wf.getEstimatedCompletionTime(env)
        arrival_time = wf.arrivalTime
        deadline = wf.deadline
        old_makespan += ect - arrival_time
        old_tardiness += max(ect - deadline, 0)

    for i, job in enumerate(server.wait_list):
        job.finishTime = new_p[i] + now + (job.data_down / server.bandwidth)

    new_makespan = 0
    new_tardiness = 0
    for wf in workflow_list:
        ect = wf.getEstimatedCompletionTime(env)
        arrival_time = wf.arrivalTime
        deadline = wf.deadline
        new_makespan += ect - arrival_time
        new_tardiness += max(ect - deadline, 0)

    for i, job in enumerate(server.wait_list):
        job.finishTime = None

    makespan_reward = old_makespan - new_makespan
    tardiness_reward = old_tardiness - new_tardiness

    return np.clip(tardiness_reward / len(server.wait_list), -1, 1)


def get_reward_S_with_deadline_2(env, job, server):
    pass
