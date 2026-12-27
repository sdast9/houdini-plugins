"""Main tab parameter templates."""

import hou

from .helpers import READ_ONLY, TIME_MAPPING_TOKENS, _read_only_text


def build_main_tab():
    main = hou.FolderParmTemplate("main_folder", "Main",
                                  folder_type=hou.folderType.Tabs)
    main.addParmTemplate(hou.StringParmTemplate(
        "PVD_file", "PVD File", 1,
        string_type=hou.stringParmType.FileReference,
        tags={"filechooser_pattern": "*.pvd"},
        script_callback="hou.phm().start(kwargs)",
        script_callback_language=hou.scriptLanguage.Python,
        help="The .pvd file PolyFEM wrote in its output folder (sim.pvd by "
             "default). It lists one result file per saved time step; those "
             "steps are mapped to Houdini frames when you press Refresh / Set "
             "Playbar."))
    main.addParmTemplate(hou.ButtonParmTemplate(
        "refresh", "Refresh / Set Playbar",
        script_callback="hou.phm().refresh(kwargs)",
        script_callback_language=hou.scriptLanguage.Python,
        help="Re-read the PVD file (e.g. while a simulation is still writing "
             "steps), rebuild the field menus, and optionally set the playbar "
             "range to the available time steps."))
    main.addParmTemplate(hou.ToggleParmTemplate(
        "update_playbar", "Set Playbar Range on Refresh", default_value=True,
        help="Update Houdini's playbar range when loading a PVD or pressing "
             "Refresh. Turn off when you have several Read PVD nodes or a "
             "PolyFEM animation timeline you do not want overwritten."))
    main.addParmTemplate(hou.ToggleParmTemplate(
        "follow_running", "Follow Running Simulation", default_value=False,
        script_callback="hou.phm().toggle_follow_running(kwargs)",
        script_callback_language=hou.scriptLanguage.Python,
        help="Periodically check the PVD file for new output steps while "
             "PolyFEM is running, refresh the display, and jump to the "
             "latest step. Turns itself off automatically when "
             "run-manifest.json reports that the run has finished."))
    follow_interval = hou.FloatParmTemplate(
        "follow_interval", "Poll Interval (s)", 1, default_value=(3.0,),
        min=0.5, max=60.0, min_is_strict=True,
        help="Seconds between checks while Follow Running Simulation is on.")
    follow_interval.setConditional(
        hou.parmCondType.DisableWhen, "{ follow_running == 0 }")
    follow_interval.setConditional(
        hou.parmCondType.HideWhen, "{ follow_running == 0 }")
    main.addParmTemplate(follow_interval)
    main.addParmTemplate(hou.MenuParmTemplate(
        "time_mapping", "Time Mapping", TIME_MAPPING_TOKENS,
        menu_labels=("Automatic", "One Frame per Output Step",
                     "Simulation Time"),
        default_value=1,
        script_callback="hou.phm().time_mapping_changed(kwargs)",
        script_callback_language=hou.scriptLanguage.Python,
        help="Which time step each Houdini frame shows. One Frame per Output "
             "Step (the default): frame k shows step k, so the playbar has "
             "exactly one frame per solved output step (0..N-1). Automatic: "
             "Simulation Time with the PolyFEM node's own Start Frame and "
             "Time Scale when the run was written by it (input/hda_scene.json), "
             "one frame per output step otherwise. Simulation Time: Houdini "
             "time is simulation time (simulation time = Start Time + "
             "(frame's time - Start Frame's time) x Time Scale), so the "
             "results play back in step with keyframed loads and obstacle "
             "motions; a frame shows the last step at or before its "
             "simulation time."))
    start_frame = hou.FloatParmTemplate(
        "time_start_frame", "Start Frame", 1, default_value=(1.0,),
        min=0.0, max=240.0,
        script_callback="hou.phm().time_mapping_changed(kwargs)",
        script_callback_language=hou.scriptLanguage.Python,
        help="Simulation Time mapping: the Houdini frame at which the run's "
             "first step (its start time) is shown.")
    start_frame.setConditional(hou.parmCondType.HideWhen,
                               "{ time_mapping != time }")
    main.addParmTemplate(start_frame)
    time_scale = hou.FloatParmTemplate(
        "time_scale", "Time Scale", 1, default_value=(1.0,),
        min=0.001, max=10.0,
        script_callback="hou.phm().time_mapping_changed(kwargs)",
        script_callback_language=hou.scriptLanguage.Python,
        help="Simulation Time mapping: simulated time per unit of Houdini "
             "time (1 = one simulated second per Houdini second).")
    time_scale.setConditional(hou.parmCondType.HideWhen,
                              "{ time_mapping != time }")
    main.addParmTemplate(time_scale)
    sim_time = hou.StringParmTemplate(
        "sim_time_status", "Simulation Time", 1,
        default_expression=(
            "hou.pwd().hdaModule().sim_time_text(hou.pwd())",),
        default_expression_language=(hou.scriptLanguage.Python,),
        help="Read-only: the time step on screen and its simulation time.")
    sim_time.setConditional(hou.parmCondType.DisableWhen, READ_ONLY)
    main.addParmTemplate(sim_time)
    source_block = hou.StringParmTemplate(
        "source_block", "Source Block", 1, default_value=("Volume",),
        menu_type=hou.menuType.StringReplace,
        script_callback="hou.phm().source_changed(kwargs)",
        script_callback_language=hou.scriptLanguage.Python,
        help="Which part of the result to load as the main geometry: Volume "
             "(the solid elements), Surface (boundary faces with normals, "
             "sidesets, tractions), Contact (contact and friction forces per "
             "surface node) or Points (FEM nodes). Only blocks present in the "
             "current PVD frame are listed; enable the matching options in "
             "the PolyFEM node's Output tab to produce the others.")
    source_block.setItemGeneratorScript(
        "hou.phm().source_block_menu(kwargs)")
    source_block.setItemGeneratorScriptLanguage(hou.scriptLanguage.Python)
    main.addParmTemplate(source_block)
    check = hou.ButtonParmTemplate(
        "check_sequence", "Check Sequence",
        script_callback="hou.phm().check_sequence(kwargs)",
        script_callback_language=hou.scriptLanguage.Python,
        help="Read the selected block once per output step to find missing files, "
             "unreadable data and changes in mesh topology. This can take time on "
             "large runs. Cancel with Esc. No files or display settings are changed.")
    check.setConditional(hou.parmCondType.DisableWhen, '{ PVD_file == "" }')
    main.addParmTemplate(check)
    avail = hou.StringParmTemplate(
        "availability_status", "Available Data", 1,
        default_value=("Select a PVD file to inspect its renderable data.",),
        help="Read-only summary of what the loaded result contains (blocks, "
             "fields, bodies, fibers) and therefore which controls below are "
             "usable.")
    avail.setConditional(hou.parmCondType.DisableWhen, READ_ONLY)
    main.addParmTemplate(avail)
    main.addParmTemplate(_read_only_text(
        "run_summary_status", "Run Summary",
        "hou.pwd().hdaModule().run_summary_text(hou.pwd())",
        "Read-only summary from PolyFEM's run-manifest.json (status, exit "
        "code, wall time, peak memory, rollbacks, AL stagnations, and "
        "contact history-sensitivity counters when present).",
        lines="2-5"))
    main.addParmTemplate(hou.MenuParmTemplate(
        "field_time_scope", "Field Availability Scope",
        ("current", "every", "any"),
        menu_labels=("Current Frame (fast)",
                     "Every Frame (scans whole sequence - slow)",
                     "Any Frame (scans whole sequence - slow)"),
        default_value=0,
        script_callback="hou.phm().time_scope_changed(kwargs)",
        script_callback_language=hou.scriptLanguage.Python,
        help="Controls which fields appear in menus. Current Frame only "
             "inspects the displayed frame and is fast; a stale selection "
             "simply shows the Unavailable Field Color, never an error. Every "
             "Frame and Any Frame must inspect every result file in the sequence to find "
             "intermittent fields and label their coverage -- this can take a "
             "while for long sequences of large meshes and there is no way "
             "around it (the field list lives inside each file)."))
    main.addParmTemplate(hou.ToggleParmTemplate(
        "remesh_mode", "Remeshing Mode", default_value=False,
        help="Rebuild topology every frame (needed for remeshing runs). This "
             "makes every frame change re-parse and rebuild the mesh, so "
             "scrubbing is much slower; leave off unless the topology actually "
             "changes over time. Off = topology parsed once and cached."))
    topo_frame = hou.IntParmTemplate(
        "topo_frame", "Topology Frame", 1, default_value=(0,),
        help="When Remeshing Mode is off, the mesh connectivity is read once "
             "from the time step this Houdini frame shows (through Time "
             "Mapping, like the playbar) and reused for every other frame "
             "(only positions and fields change). Leave at 0 (the first "
             "step) unless that step is missing or damaged.")
    topo_frame.setConditional(
        hou.parmCondType.DisableWhen, "{ remesh_mode == 1 }")
    main.addParmTemplate(topo_frame)
    main.addParmTemplate(hou.ToggleParmTemplate(
        "cache", "Cache Frames", default_value=True,
        script_callback="hou.phm().toggle_cache(kwargs)",
        script_callback_language=hou.scriptLanguage.Python,
        help="Keep the imported mesh and fields for faster scrubbing. "
             "Revisiting a step already in memory reuses its data. Color, "
             "deformation and clipping still update live. Old steps drop "
             "out as the cache fills. Reference data and overlays may need "
             "other files. Use Preload Playback to prepare a short interval, "
             "or turn this off to release the frame cache."))
    ahead = hou.ToggleParmTemplate(
        "read_ahead", "Read Ahead", default_value=True,
        script_callback="hou.phm().change_read_ahead(kwargs)",
        script_callback_language=hou.scriptLanguage.Python,
        help="Prepare one neighboring step in the background after showing "
             "step zero or moving in sequence. Skips small steps, low memory "
             "and live simulations. Uses up to 512 MiB for the next primary "
             "mesh and 192 MiB for layers outside the frame cache, plus "
             "temporary decoding space. Turn off to reduce background reads.")
    ahead.setConditional(hou.parmCondType.DisableWhen,
                         "{ cache == 0 } { follow_running == 1 }")
    main.addParmTemplate(ahead)
    mac_ui = hou.IntParmTemplate(
        "mac_playback_ui", "Mac Playback UI", 1,
        default_expression=("int(__import__('sys').platform == 'darwin' and hou.isUIAvailable())",),
        default_expression_language=(hou.scriptLanguage.Python,))
    mac_ui.hide(True)
    main.addParmTemplate(mac_ui)
    sustain = hou.ToggleParmTemplate(
        "sustain_playback", "Sustain Playback on Mac", default_value=False,
        help="Try this if long playback slows when Houdini is in the background. "
             "Mark each displayed result read as user activity during playback. "
             "May use more power. Allows idle sleep. Skips live runs, Low Power "
             "Mode and serious thermal pressure. Playback speed still depends "
             "on the data, viewport and system load.")
    sustain.setConditional(hou.parmCondType.HideWhen, "{ mac_playback_ui == 0 }")
    sustain.setConditional(hou.parmCondType.DisableWhen,
                           '{ follow_running == 1 } { PVD_file == "" }')
    main.addParmTemplate(sustain)
    keep_view = hou.ToggleParmTemplate(
        "cache_view", "Cache Finished Views", default_value=False,
        script_callback="hou.phm().toggle_view_cache(kwargs)",
        script_callback_language=hou.scriptLanguage.Python,
        help="For short loops, also cache each fully colored Houdini frame, "
             "including layers, clipping and glyphs. Shares Cache Memory Limit "
             "with imported steps, so fewer frames fit. Display edits rebuild "
             "the view. Turn off for long simulations or frequent style edits.")
    keep_view.setConditional(hou.parmCondType.DisableWhen,
                             "{ cache == 0 } { follow_running == 1 }")
    main.addParmTemplate(keep_view)
    cache_limit = hou.FloatParmTemplate(
        "cache_memory_gb", "Cache Memory Limit (GB)", 1,
        default_value=(0.0,), min=0.0, max=512.0,
        help="Estimated budget for cached frames. A new node starts at the "
             "system memory available when it was created. Zero uses half "
             "of physical memory. The largest imported step and optional finished "
             "view since Clear Cache set the estimated capacity. Houdini drops "
             "old frames and keeps at least one per active cache. Parsed files and other Houdini "
             "nodes also use memory. Lower this if other programs need room.")
    cache_limit.setConditional(hou.parmCondType.DisableWhen, "{ cache == 0 }")
    main.addParmTemplate(cache_limit)
    cache_status = hou.StringParmTemplate(
        "cache_status", "Cache Status", 1,
        default_expression=(
            "hou.pwd().hdaModule().cache_status_text(hou.pwd())",),
        default_expression_language=(hou.scriptLanguage.Python,),
        help="Shows the current count and estimated capacity. With Cache Finished "
             "Views on, look at the view count first. A saved view can skip the raw "
             "cache, so its count may be unavailable. Pending counts update after "
             "a frame cooks. Checking status never loads a frame.")
    cache_status.setConditional(hou.parmCondType.DisableWhen, READ_ONLY)
    main.addParmTemplate(cache_status)
    memory_status = hou.StringParmTemplate(
        "memory_status", "Memory", 1,
        default_expression=(
            "hou.pwd().hdaModule().memory_status_text(hou.pwd())",),
        default_expression_language=(hou.scriptLanguage.Python,),
        help="Read-only: memory used by Houdini, and the computer's used, "
             "total and available memory (available = what can still be "
             "handed out without swapping).")
    memory_status.setConditional(hou.parmCondType.DisableWhen, READ_ONLY)
    main.addParmTemplate(memory_status)
    cache_epoch = hou.IntParmTemplate(
        "cache_epoch", "cache_epoch", 1, default_value=(0,),
        help="Internal, hidden: counts Clear Cache presses so Cache Status "
             "refreshes immediately.")
    cache_epoch.hide(True)
    main.addParmTemplate(cache_epoch)
    data_epoch = hou.IntParmTemplate(
        "data_epoch", "data_epoch", 1, default_value=(0,),
        help="Internal, hidden: counts Refreshes that found rewritten result "
             "files, so the topology and frame stages read them again.")
    data_epoch.hide(True)
    main.addParmTemplate(data_epoch)
    preload = hou.ButtonParmTemplate(
        "preload_playback", "Preload Playback",
        script_callback="hou.phm().preload_playback(kwargs)",
        script_callback_language=hou.scriptLanguage.Python,
        help="Read the steps in the playback range once for faster scrubbing. "
             "The current frame stays put. Stops at the estimated cache limit, "
             "low available memory or a missing step. Press Esc to stop early. "
             "Narrow the playback range to focus on a particular interval.")
    preload.setConditional(hou.parmCondType.DisableWhen,
                           '{ cache == 0 } { follow_running == 1 } { PVD_file == "" }')
    preload.setJoinWithNext(True)
    main.addParmTemplate(preload)
    main.addParmTemplate(hou.ButtonParmTemplate(
        "clear_cache", "Clear Cache",
        script_callback="hou.phm().clear_cache(kwargs)",
        script_callback_language=hou.scriptLanguage.Python,
        help="Release the cooked frames and reset the size estimate. The "
             "current frame may be cached again right away. Use Refresh / "
             "Set Playbar after a simulation rewrites the same folder."))
    return main
