
from pathlib import Path
import streamlit as st

st.set_page_config(
    page_title="Research Assistant AI Studio",
    page_icon="🧠",
    layout="wide",
    initial_sidebar_state="expanded",
)


with st.sidebar:
    st.markdown("### Workspace")

    view = st.radio(
        "Navigation",
        ["AI Assistant", "GPU Monitor", "Performance Lab"],
        label_visibility="collapsed",
        key="workspace_view",
    )

    if view == "AI Assistant":
        if st.button("New Conversation", use_container_width=True):
            st.session_state["ai_chat_history"] = []
            st.session_state.pop("pending_agent_request", None)
            st.rerun()

    st.divider()
    st.caption("INFERENCE ENGINE")
    st.markdown("**Qwen3 4B**")
    st.caption("Ollama | Local")


if view == "GPU Monitor":
    from research_assistant.gpu.gpu_telemetry import read_gpu_telemetry
    from research_assistant.gpu.gpu_processes import read_gpu_processes

    st.subheader("GPU Monitoring")
    st.caption("NVIDIA hardware telemetry")

    live_enabled = st.toggle(
        "Enable live monitoring",
        key="live_gpu_sampling",
    )

    @st.fragment(run_every="2s" if live_enabled else None)
    def render_gpu_monitor():

        if st.session_state.get("live_gpu_sampling", False):
            try:
                sample = read_gpu_telemetry()
            except RuntimeError as exc:
                st.error(f"GPU telemetry failed: {exc}")
                return

            st.session_state["gpu_latest"] = sample

            history = st.session_state.get("gpu_history", [])

            if history and "Sample" not in history[0]:
                history = []
                st.session_state["gpu_sample_number"] = 0

            sample_number = (
                st.session_state.get("gpu_sample_number", 0) + 1
            )

            st.session_state["gpu_sample_number"] = sample_number

            history.append({
                "Sample": sample_number,
                "GPU utilization (%)": sample["utilization_percent"],
                "Temperature (°C)": sample["temperature_c"],
            })

            st.session_state["gpu_history"] = history[-90:]

        sample = st.session_state.get("gpu_latest")

        if sample is None:
            st.info("Enable monitoring to collect GPU measurements.")
            return

        st.markdown(f"### {sample['name']}")

        c1, c2, c3, c4 = st.columns(4)

        c1.metric(
            "GPU Utilization",
            f"{sample['utilization_percent']}%",
        )

        c2.metric(
            "VRAM Used",
            f"{sample['memory_used_mib']} MiB",
        )

        c3.metric(
            "Temperature",
            f"{sample['temperature_c']} °C",
        )

        c4.metric(
            "Power Draw",
            f"{sample['power_w']:.1f} W"
            if sample["power_w"] is not None
            else "Unavailable",
        )

        memory_percent = (
            sample["memory_used_mib"]
            / sample["memory_total_mib"]
            * 100
        )

        st.caption(
            f"VRAM: {sample['memory_used_mib']} "
            f"of {sample['memory_total_mib']} MiB"
        )

        st.progress(
            max(0, min(100, int(memory_percent)))
        )

        st.divider()
        st.markdown("### GPU Telemetry History")

        history = st.session_state.get("gpu_history", [])

        if history:
            st.caption(
                f"Samples collected: "
                f"{st.session_state['gpu_sample_number']}"
            )

            left, right = st.columns(2)

            with left:
                st.markdown("**GPU Utilization**")
                st.line_chart(
                    history,
                    x="Sample",
                    y="GPU utilization (%)",
                    height=240,
                )

            with right:
                st.markdown("**GPU Temperature**")
                st.line_chart(
                    history,
                    x="Sample",
                    y="Temperature (°C)",
                    height=240,
                )

        if not st.session_state.get("live_gpu_sampling", False):
            st.caption("Monitoring paused. Showing last measurement.")

    render_gpu_monitor()

    st.divider()

    with st.expander("GPU Processes", expanded=False):

        if st.button("Refresh Process List"):
            try:
                st.session_state["gpu_process_list"] = (
                    read_gpu_processes()
                )
            except RuntimeError as exc:
                st.error(f"Process retrieval failed: {exc}")

        processes = st.session_state.get("gpu_process_list")

        if processes:
            st.caption(
                f"{processes['count']} processes reported by NVIDIA"
            )

            st.dataframe(
                processes["processes"],
                use_container_width=True,
                hide_index=True,
                height=220,
            )

            st.caption(
                "Process presence does not establish "
                "individual GPU utilization."
            )

if view == "Performance Lab":
    import pandas as pd

    st.subheader("Inference Performance")
    st.caption("Qwen3 benchmark and baseline regression analysis")

    baseline_path = Path("results/workload_baseline_monitored.json")

    if not baseline_path.is_file():
        st.error("Benchmark baseline is missing.")

    if st.button(
        "Run Benchmark",
        type="primary",
        disabled=not baseline_path.is_file(),
    ):
        from research_assistant.workloads.workload_evaluator import (
            evaluate_workload
        )

        st.session_state.pop("benchmark_result", None)

        try:
            with st.spinner("Running inference benchmark..."):
                result = evaluate_workload()

            st.session_state["benchmark_result"] = result

        except Exception as exc:
            st.error(f"Benchmark failed: {exc}")

    result = st.session_state.get("benchmark_result")

    if result:
        benchmark = result["benchmark"]
        comparison = result["comparison"]

        st.markdown(f"### Model: {benchmark['model']}")

        speed_col, latency_col = st.columns(2)

        speed_col.metric(
            "Generation Speed",
            f"{benchmark['average_speed']:.2f} tokens/s",
            delta=f"{comparison['speed_change_percent']:+.2f}%",
        )

        latency_col.metric(
            "Average Wall Latency",
            f"{benchmark['average_latency']:.2f} s",
            delta=f"{comparison['latency_change_percent']:+.2f}%",
            delta_color="inverse",
        )

        st.markdown("### Regression Analysis")

        if comparison["status"] == "within_tolerance":
            st.success("Within tolerance: no regression detected.")
        else:
            st.warning("Possible performance regression detected.")


        st.caption(
            f"Baseline: {comparison['baseline_speed']:.2f} tokens/s"
            f"  |  {comparison['baseline_latency']:.2f} s"
        )

        st.markdown("### GPU Measurements")

        metrics = benchmark.get("gpu_metrics")

        if metrics:
            g1, g2, g3 = st.columns(3)

            g1.metric(
                "Average GPU Utilization",
                f"{metrics['average_utilization_percent']:.1f}%",
            )

            g2.metric(
                "Peak VRAM",
                f"{metrics['peak_memory_used_mib']} MiB",
            )

            g3.metric(
                "Maximum Temperature",
                f"{metrics['maximum_temperature_c']} °C",
            )
        else:
            st.info("GPU telemetry was unavailable.")

        st.caption(
            f"{benchmark['runs']} measured inference runs, "
            "preceded by one warmup run."
        )


        st.divider()
        st.markdown("### Performance Across Runs")

        with st.expander("Individual Run Performance", expanded=False):

            run_results = benchmark.get("run_results", [])

            if run_results:
                run_df = pd.DataFrame([
                    {
                        "Run": index,
                        "Generation Speed": run["tokens_per_second"],
                        "Wall Latency": run["wall_time_s"],
                    }
                    for index, run in enumerate(run_results, start=1)
                ])

                left, right = st.columns(2)

                with left:
                    st.caption("Generation speed")
                    st.line_chart(
                        run_df,
                        x="Run",
                        y="Generation Speed",
                        height=200,
                    )

                with right:
                    st.caption("Wall latency")
                    st.line_chart(
                        run_df,
                        x="Run",
                        y="Wall Latency",
                        height=200,
                    )

                st.dataframe(
                    run_df,
                    hide_index=True,
                    use_container_width=True,
                )

            else:
                st.info("Individual run measurements unavailable.")
        with st.expander("GPU Diagnostic Evidence"):
            st.write(
                "Telemetry status:",
                benchmark.get("gpu_telemetry_status", "Unknown")
            )

            gpu_evidence = benchmark.get("gpu_metrics")

            if gpu_evidence:
                st.json(gpu_evidence)
            else:
                st.warning("GPU diagnostic data unavailable.")

            errors = benchmark.get("gpu_telemetry_errors", [])

            if errors:
                st.write("Telemetry errors:", errors)
        st.divider()
        st.markdown("### Benchmark Power Environment")

        before = benchmark.get("power_environment_before", {})
        after = benchmark.get("power_environment_after", {})

        def format_power(data, key):
            value = data.get(key) if isinstance(data, dict) else None

            if isinstance(value, (int, float)):
                return f"{value:.1f} W"

            return "Unavailable"

        before_col, after_col = st.columns(2)

        with before_col:
            with st.container(border=True):
                st.caption("BEFORE BENCHMARK")

                st.metric(
                    "GPU Power Ceiling",
                    format_power(before, "current_power_limit_w"),
                )

                st.caption(
                    "Default power limit: "
                    + format_power(before, "default_power_limit_w")
                )

        with after_col:
            with st.container(border=True):
                st.caption("AFTER BENCHMARK")

                st.metric(
                    "GPU Power Ceiling",
                    format_power(after, "current_power_limit_w"),
                )

                st.caption(
                    "Default power limit: "
                    + format_power(after, "default_power_limit_w")
                )

        st.caption(
            "Power limits are sampled before warmup and after "
            "the benchmark. They do not represent continuous "
            "measurements during inference."
        )

    else:
        st.info("Run the benchmark to display performance results.")

if view == "AI Assistant":


    if "ai_chat_history" not in st.session_state:
        st.session_state["ai_chat_history"] = []

    history = st.session_state["ai_chat_history"]


    st.html("""
    <style>
    @keyframes raShine {
        0%, 10% {
            background-position: 100% center;
        }
        65%, 100% {
            background-position: 0% center;
        }
    }

    .ra-shimmer {
        display: inline-block;
        font-weight: 700;
        letter-spacing: -0.03em;

        background-image: linear-gradient(
            90deg,
            #B8C6D9 0%,
            #B8C6D9 40%,
            #FFFFFF 47%,
            #69E5C0 50%,
            #FFFFFF 53%,
            #B8C6D9 60%,
            #B8C6D9 100%
        );

        background-size: 300% 100%;
        background-repeat: no-repeat;

        background-clip: text;
        -webkit-background-clip: text;
        color: transparent;
        -webkit-text-fill-color: transparent;

        animation: raShine 5.5s linear infinite;
    }
    </style>
    """)


    if not history:
        # Empty conversation: centered welcome
        st.markdown(
            "<div style='height: 18vh;'></div>",
            unsafe_allow_html=True,
        )

        left, center, right = st.columns([1, 2.5, 1])

        with center:
            st.html("""
                <div style="text-align: center; margin-bottom: 25px;">
                    <span class="ra-shimmer"
                          style="font-size: 2.6rem;">
                        Research Assistant
                    </span>
                </div>
            """)

            question = st.chat_input(
                "Ask anything...",
                key="unified_chat_input",
            )

    else:
        # Active conversation: compact title at top
        st.html("""
            <div style="margin-bottom: 18px;">
                <span class="ra-shimmer"
                      style="font-size: 1.6rem;">
                    Research Assistant
                </span>
            </div>
        """)

        with st.container(height=920, border=False):

            # Display conversation history
            for message in history:
                with st.chat_message(message["role"]):
                    st.markdown(message["content"])

                    if message["role"] == "assistant":
                        tool_results = message.get(
                            "tool_results", []
                        )

                        if tool_results:
                            with st.expander("Tool Execution Details"):
                                for tool in tool_results:
                                    st.markdown(
                                        f"**Executed: `{tool['name']}`**"
                                    )
                                    st.json(tool["result"])

            # Process pending question within the chat area
            pending = st.session_state.get(
                "pending_agent_request"
            )

            if pending:
                from research_assistant.agent.gpu_agent import (
                    run_gpu_agent
                )


                with st.chat_message("assistant"):
                    answer_placeholder = st.empty()
                    streamed_parts = []

                    def display_token(piece):
                        streamed_parts.append(piece)
                        answer_placeholder.markdown(
                            "".join(streamed_parts) + " ▌"
                        )

                    try:
                        with st.status(
                            "Agent processing request...",
                            expanded=False,
                        ) as status:

                            result = run_gpu_agent(
                                pending["question"],
                                history=pending["history"],
                                on_token=display_token,
                            )

                            status.update(
                                label="Agent execution completed",
                                state="complete",
                            )

                        if result and result.get("answer"):
                            answer_placeholder.markdown(
                                result["answer"]
                            )

                            reply = {
                                "role": "assistant",
                                "content": result["answer"],
                                "tool_results": result.get(
                                    "tool_results", []
                                ),
                            }
                        else:
                            reply = {
                                "role": "assistant",
                                "content": "The agent could not complete this request.",
                                "tool_results": [],
                            }
                            answer_placeholder.markdown(
                                reply["content"]
                            )

                    except Exception as exc:
                        reply = {
                            "role": "assistant",
                            "content": f"Agent execution failed: {exc}",
                            "tool_results": [],
                        }
                        answer_placeholder.error(reply["content"])

                        if result and result.get("answer"):
                            reply = {
                                "role": "assistant",
                                "content": result["answer"],
                                "tool_results": result.get(
                                    "tool_results", []
                                ),
                            }
                        else:
                            reply = {
                                "role": "assistant",
                                "content": "The agent could not complete this request.",
                                "tool_results": [],
                            }

                    except Exception as exc:
                        reply = {
                            "role": "assistant",
                            "content": f"Agent execution failed: {exc}",
                            "tool_results": [],
                        }

                st.session_state["ai_chat_history"].append(reply)
                st.session_state.pop("pending_agent_request", None)
                st.rerun()

        question = st.chat_input(
            "Ask a followup question...",
            key="unified_chat_input",
        )

    # Submit question immediately
    if question:
        prior_messages = list(
            st.session_state["ai_chat_history"]
        )

        st.session_state["ai_chat_history"].append({
            "role": "user",
            "content": question,
        })

        st.session_state["pending_agent_request"] = {
            "question": question,
            "history": prior_messages,
        }

        st.rerun()