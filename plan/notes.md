# 只读分析证据索引

日期：2026-11-02。B/O 绝对根路径见主计划。源码仅读取；此索引仅写入 plan。

## 归一化差异清单

对共同 .py/.yaml/.yml/.txt 文件统一换行/BOM 后比较；非算法差异仍需按主计划分类。

- 共同文件有文本差异：`eval_analysis\plot_data\plot_evaluation_result.py`
- 共同文件有文本差异：`eval_analysis\plot_data\plot_learning_curve.py`
- 共同文件有文本差异：`eval_analysis\process_data\process_all_data.py`
- 共同文件有文本差异：`frea\agent\agent_utils\agent_state_encoder.py`
- 共同文件有文本差异：`frea\agent\rl\ppo.py`
- 共同文件有文本差异：`frea\carla_runner.py`
- 共同文件有文本差异：`frea\feasibility\config\HJR.yaml`
- 共同文件有文本差异：`frea\feasibility\dataset.py`
- 共同文件有文本差异：`frea\feasibility\HJ_Reachability.py`
- 共同文件有文本差异：`frea\feasibility\train_feasibility.py`
- 共同文件有文本差异：`frea\gym_carla\env_wrapper.py`
- 共同文件有文本差异：`frea\gym_carla\envs\carla_env.py`
- 共同文件有文本差异：`frea\gym_carla\rollout_buffer.py`
- 共同文件有文本差异：`frea\scenario\__init__.py`
- B 独有：`frea\scenario\config\fppo_rs_eval.yaml`
- B 独有：`frea\scenario\config\fppo_rs_train.yaml`
- B 独有：`frea\scenario\config\ppo_eval.yaml`
- B 独有：`frea\scenario\config\ppo_train.yaml`
- B 独有：`frea\scenario\config\standard_eval.yaml`
- B 独有：`frea\scenario\config\standard_train.yaml`
- 共同文件有文本差异：`frea\scenario\scenario_data_loader.py`
- 共同文件有文本差异：`frea\scenario\scenario_definition\route_scenario.py`
- 共同文件有文本差异：`frea\scenario\scenario_policy\rl\ppo.py`
- 共同文件有文本差异：`frea\scenario\tools\scenario_utils.py`
- B 独有：`frea\util\checkpoint.py`
- 共同文件有文本差异：`frea\util\logger.py`
- 共同文件有文本差异：`frea\util\metric_util.py`
- 共同文件有文本差异：`frea\util\torch_util.py`
- 共同文件有文本差异：`requirements.txt`
- 共同文件有文本差异：`scripts\run.py`
- 共同文件有文本差异：`setup.py`
- 共同文件有文本差异：`tools\convert_pretrained_ckpt.py`

## 核心源文件 SHA256 与类/函数定位

行号来自本次读取的 AST；链接使用绝对路径。哈希用于后续确认来源未变，不表示动态验证通过。

### B/scripts/run.py

[run.py](D:/work/cug/paper/FREA/scripts/run.py)

SHA256: `62a55701dc4e999fe5e20bc92804534e6b7f84cb02597e24f8b712d4150f8cea`


### B/frea/carla_runner.py

[carla_runner.py](D:/work/cug/paper/FREA/frea/carla_runner.py)

SHA256: `e35be544280f361bf567a7f7a3506fa9af71459ec5c3a2d29670b1505af0adaa`

- `CarlaRunner`：40
  - `CarlaRunner.__init__`：41
  - `CarlaRunner._init_world`：200
  - `CarlaRunner._init_renderer`：212
  - `CarlaRunner.train`：242
  - `CarlaRunner.eval`：323
  - `CarlaRunner.collect_feasibility_data`：387
  - `CarlaRunner.run`：432
  - `CarlaRunner.check_onpolicy`：510
  - `CarlaRunner.check_continue_training`：545
  - `CarlaRunner.check_feasibility_data_exists`：558
  - `CarlaRunner.close`：570

### B/frea/scenario/__init__.py

[__init__.py](D:/work/cug/paper/FREA/frea/scenario/__init__.py)

SHA256: `6cb304d5ece4bc92a458d8ff261c1a3894d5163c6b89d259d92223ebfc89f338`


### B/frea/scenario/scenario_policy/rl/ppo.py

[ppo.py](D:/work/cug/paper/FREA/frea/scenario/scenario_policy/rl/ppo.py)

SHA256: `e71fe37d226b9ff7630004d10790c3b033f254ecdaa8985e16dd995d70e8a132`

- `PPO`：24
  - `PPO.__init__`：28
  - `PPO.set_mode`：75
  - `PPO.lr_decay`：86
  - `PPO.info_process`：95
  - `PPO.get_action`：112
  - `PPO.get_advantages_GAE`：129
  - `PPO.train`：146
  - `PPO.save_model`：214
  - `PPO.load_model`：229

### B/frea/scenario/scenario_policy/rl/fppo_adv.py

[fppo_adv.py](D:/work/cug/paper/FREA/frea/scenario/scenario_policy/rl/fppo_adv.py)

SHA256: `fa19e5b3798ccc8fd73829650d9febf0ce27580e2de4faed054fb765769ccc3d`

- `FPPOAdv`：19
  - `FPPOAdv.__init__`：24
  - `FPPOAdv.set_feasibility_policy`：27
  - `FPPOAdv.get_feasibility_advantage_GAE`：32
  - `FPPOAdv.get_feasibility_Vs`：57
  - `FPPOAdv.get_surrogate_advantages`：67
  - `FPPOAdv.train`：83

### B/frea/util/metric_util.py

[metric_util.py](D:/work/cug/paper/FREA/frea/util/metric_util.py)

SHA256: `e4f69d73e524174df1070428ed1d4153126bc63e009e390c5b2888220cfa6bde`

- `cal_out_of_road_length`：21
- `cal_avg_yaw_velocity`：38
- `get_route_scores`：51
- `parse_args`：151

### B/frea/util/logger.py

[logger.py](D:/work/cug/paper/FREA/frea/util/logger.py)

SHA256: `dd74ed9900049ea3fdf28e39d80f27dd9790f25c0041453e1039af4849fcdd37`

- `setup_logger_kwargs`：28
- `is_json_serializable`：54
- `convert_json`：62
- `statistics_scalar`：82
- `colorize`：112
- `colorprint`：126
- `Logger`：130
  - `Logger.__init__`：135
  - `Logger.create_eval_dir`：155
  - `Logger.add_eval_results`：170
  - `Logger.save_eval_results`：177
  - `Logger.print_eval_results`：183
  - `Logger.log`：188
  - `Logger.log_dict`：192
  - `Logger.save_config`：196
  - `Logger.init_video_recorder`：205
  - `Logger.add_frame`：208
  - `Logger.save_video`：211

### B/frea/util/checkpoint.py

[checkpoint.py](D:/work/cug/paper/FREA/frea/util/checkpoint.py)

SHA256: `21f810cd44af5485a68d8f1da5940d74df1b7636b4842dd047538f0546e74949`

- `load_trusted_checkpoint`：7

### B/frea/gym_carla/rollout_buffer.py

[rollout_buffer.py](D:/work/cug/paper/FREA/frea/gym_carla/rollout_buffer.py)

SHA256: `b6e8c359b1bb2110ca34e2ddc78ee50439036ef566a867add179da20bb83190a`

- `RolloutBuffer`：16
  - `RolloutBuffer.__init__`：21
  - `RolloutBuffer.reset_buffer`：76
  - `RolloutBuffer.process_CBV_data`：117
  - `RolloutBuffer.store`：200
  - `RolloutBuffer.get`：322
  - `RolloutBuffer.check_scenario_id_for_saving`：373
  - `RolloutBuffer.save_feasibility_data`：382

### B/frea/gym_carla/envs/carla_env.py

[carla_env.py](D:/work/cug/paper/FREA/frea/gym_carla/envs/carla_env.py)

SHA256: `1744d81c8e72a658dff2120cb57afa3de48fe31328f313b7231605a145d19a40`

- `CarlaEnv`：37
  - `CarlaEnv.__init__`：42
  - `CarlaEnv._create_sensors`：117
  - `CarlaEnv._create_scenario`：152
  - `CarlaEnv._run_scenario`：174
  - `CarlaEnv.register_CBV_sensor`：177
  - `CarlaEnv.CBVs_selection`：197
  - `CarlaEnv.reset`：231
  - `CarlaEnv._attach_sensor`：275
  - `CarlaEnv.visualize_actors`：309
  - `CarlaEnv.step_before_tick`：319
  - `CarlaEnv.step_after_tick`：353
  - `CarlaEnv._get_info`：407
  - `CarlaEnv._get_actor_polygons`：447
  - `CarlaEnv._get_obs`：468
  - `CarlaEnv._get_reward`：563
  - `CarlaEnv._get_scenario_reward`：592
  - `CarlaEnv._get_CBVs_terminated`：623
  - `CarlaEnv._get_CBVs_truncated`：636
  - `CarlaEnv.get_ego_collision_status`：653
  - `CarlaEnv._terminal`：667
  - `CarlaEnv._remove_sensor`：670
  - `CarlaEnv._remove_CBV_sensor`：691
  - `CarlaEnv._remove_ego`：698
  - `CarlaEnv._remove_and_clean_CBV`：703
  - `CarlaEnv._reset_variables`：735
  - `CarlaEnv.clean_up`：746

### B/frea/gym_carla/envs/utils.py

[utils.py](D:/work/cug/paper/FREA/frea/gym_carla/envs/utils.py)

SHA256: `4ece1565413cd325857139c73bf24d11fe33fe2d4617d81cc845d7d366a5dcd5`

- `linear_map`：25
- `get_actor_off_road`：30
- `get_closest_CBV_flag`：43
- `process_ego_action`：53
- `get_feasibility_V`：86
- `get_ego_obs`：92
- `get_records`：128
- `draw_trajectory`：194
- `get_ego_min_dis`：219
- `update_goal_CBV_dis`：230
- `get_CBV_ego_reward`：243
- `get_CBV_bv_reward`：257
- `get_locations_nearby_spawn_points`：270
- `find_closest_vehicle`：316
- `get_nearby_vehicles`：335
- `normalize_angle`：364
- `get_forward_speed`：371
- `get_relative_transform`：384
- `get_relative_waypoint_info`：398
- `get_relative_route_info`：416
- `get_relative_info`：457
- `check_CBV_BV_stuck`：480
- `check_interaction`：493
- `get_CBV_candidates`：513
- `get_min_distance_across_bboxes`：564
- `get_distance_across_centers`：575
- `calculate_abs_velocity`：581
- `calculate_abs_acc`：585

### B/frea/scenario/scenario_definition/route_scenario.py

[route_scenario.py](D:/work/cug/paper/FREA/frea/scenario/scenario_definition/route_scenario.py)

SHA256: `2df21e4b8c2f376bf131662c68906974339418fde66a6069a11cf55041588f5b`

- `RouteScenario`：40
  - `RouteScenario.__init__`：46
  - `RouteScenario._global_route_to_waypoints`：68
  - `RouteScenario._update_route_and_ego`：79
  - `RouteScenario._estimate_route_timeout`：102
  - `RouteScenario._spawn_ego_vehicle`：117
  - `RouteScenario.get_location_nearby_spawn_points`：137
  - `RouteScenario.initialize_actors`：150
  - `RouteScenario.activate_background_actors`：167
  - `RouteScenario.get_running_status`：175
  - `RouteScenario._create_criteria`：223
  - `RouteScenario.update_info`：242
  - `RouteScenario.update_ego_info`：285
  - `RouteScenario.clean_up`：320

### B/frea/feasibility/HJ_Reachability.py

[HJ_Reachability.py](D:/work/cug/paper/FREA/frea/feasibility/HJ_Reachability.py)

SHA256: `b8adf5a139ea251daa12b17619bce9b3ed53377af4e4414ec0bf022e65fdf152`

- `HJR`：23
  - `HJR.__init__`：27
  - `HJR.set_mode`：61
  - `HJR.lr_decay`：72
  - `HJR.get_feasibility_Vs`：79
  - `HJR.get_feasibility_Qs`：84
  - `HJR.get_feasibility_advantage`：89
  - `HJR.safe_expectile_loss`：97
  - `HJR.compute_Vh_loss`：101
  - `HJR.compute_Qh_loss`：108
  - `HJR.train`：116
  - `HJR.save_model`：160
  - `HJR.load_model`：174

### O/scripts/run.py

[run.py](D:/work/cug/paper/FREA-main/FREA-main/scripts/run.py)

SHA256: `1a3336240e2309063e92c1300fc56786ddbbb181749142e139aaca1c8971b9fd`


### O/frea/carla_runner.py

[carla_runner.py](D:/work/cug/paper/FREA-main/FREA-main/frea/carla_runner.py)

SHA256: `98304dd3c7d4007fc61bd94bf3788a947fcee994d07de17b451b16e4f31832df`

- `CarlaRunner`：41
  - `CarlaRunner.__init__`：42
  - `CarlaRunner._save_runtime_manifest`：227
  - `CarlaRunner._init_world`：236
  - `CarlaRunner._init_renderer`：252
  - `CarlaRunner.train`：282
  - `CarlaRunner.eval`：369
  - `CarlaRunner.collect_feasibility_data`：441
  - `CarlaRunner._selected_maps`：486
  - `CarlaRunner.run`：494
  - `CarlaRunner.check_onpolicy`：577
  - `CarlaRunner.check_continue_training`：612
  - `CarlaRunner.check_feasibility_data_exists`：628
  - `CarlaRunner.release_world`：640
  - `CarlaRunner.close`：648

### O/frea/scenario/__init__.py

[__init__.py](D:/work/cug/paper/FREA-main/FREA-main/frea/scenario/__init__.py)

SHA256: `b7b9ace1a0378e7d97f49b5dfb25842af9fc955d49d88993490d0febae63b652`


### O/frea/scenario/scenario_policy/rl/ppo.py

[ppo.py](D:/work/cug/paper/FREA-main/FREA-main/frea/scenario/scenario_policy/rl/ppo.py)

SHA256: `160bbb3e278af5436fdbf47a021c62da6da299993333c40eb52b72dabbab3d26`

- `PPO`：23
  - `PPO.__init__`：27
  - `PPO.set_mode`：81
  - `PPO.lr_decay`：92
  - `PPO.info_process`：101
  - `PPO.get_action`：118
  - `PPO.get_advantages_GAE`：135
  - `PPO.train`：152
  - `PPO._checkpoint_state`：220
  - `PPO._restore_checkpoint`：231
  - `PPO.save_model`：241
  - `PPO._get_candidate_agent_infos`：251
  - `PPO._get_latest_episode`：260
  - `PPO.load_model`：275

### O/frea/scenario/scenario_policy/rl/fppo_adv.py

[fppo_adv.py](D:/work/cug/paper/FREA-main/FREA-main/frea/scenario/scenario_policy/rl/fppo_adv.py)

SHA256: `0337dd89474efaa8059761e8de689356ce282f38bd2b91ea34de5fa40c44bcfb`

- `FPPOAdv`：19
  - `FPPOAdv.__init__`：24
  - `FPPOAdv.set_feasibility_policy`：27
  - `FPPOAdv.get_feasibility_advantage_GAE`：32
  - `FPPOAdv.get_feasibility_Vs`：57
  - `FPPOAdv.get_surrogate_advantages`：67
  - `FPPOAdv.train`：83

### O/frea/scenario/scenario_policy/rl/fppo_adv_band.py

[fppo_adv_band.py](D:/work/cug/paper/FREA-main/FREA-main/frea/scenario/scenario_policy/rl/fppo_adv_band.py)

SHA256: `d284eb7cf9a5ce064b31621960b7b99b64db03ef3634d60883a3b2ec32f1d258`

- `FPPOAdvBand`：9
  - `FPPOAdvBand.__init__`：14
  - `FPPOAdvBand.set_feasibility_policy`：42
  - `FPPOAdvBand.get_feasibility_advantage_GAE`：47
  - `FPPOAdvBand.get_feasibility_Vs`：62
  - `FPPOAdvBand.get_surrogate_advantages`：70
  - `FPPOAdvBand._safe_mask_mean`：83
  - `FPPOAdvBand._band_phi`：88
  - `FPPOAdvBand._compute_boundary_band_shaping`：98
  - `FPPOAdvBand.train`：135

### O/frea/scenario/scenario_policy/rl/fppo_adv_pcpo.py

[fppo_adv_pcpo.py](D:/work/cug/paper/FREA-main/FREA-main/frea/scenario/scenario_policy/rl/fppo_adv_pcpo.py)

SHA256: `c2da63a3d754a5d9b39ed701ece56132ed907dc930f7bd91f2f5f60819788eb7`

- `FPPOAdvPCPO`：19
  - `FPPOAdvPCPO.__init__`：24
  - `FPPOAdvPCPO.set_feasibility_policy`：34
  - `FPPOAdvPCPO._compute_constraint_g`：39
  - `FPPOAdvPCPO._extended_log_barrier`：46
  - `FPPOAdvPCPO._compute_constraint_intrinsic_reward`：58
  - `FPPOAdvPCPO.get_feasibility_advantage_GAE`：66
  - `FPPOAdvPCPO.get_feasibility_Vs`：91
  - `FPPOAdvPCPO.get_surrogate_advantages`：101
  - `FPPOAdvPCPO.train`：122

### O/frea/scenario/scenario_policy/rl/fppo_adv_pcpo_band.py

[fppo_adv_pcpo_band.py](D:/work/cug/paper/FREA-main/FREA-main/frea/scenario/scenario_policy/rl/fppo_adv_pcpo_band.py)

SHA256: `e019121fc20791603f40e6cef2527d42847373ef2098374b05b0c8c607ffc1ed`

- `FPPOAdvPCPOBand`：17
  - `FPPOAdvPCPOBand.__init__`：30
  - `FPPOAdvPCPOBand.set_feasibility_policy`：74
  - `FPPOAdvPCPOBand._compute_constraint_g`：79
  - `FPPOAdvPCPOBand._extended_log_barrier`：86
  - `FPPOAdvPCPOBand._compute_constraint_intrinsic_reward`：98
  - `FPPOAdvPCPOBand._safe_mask_mean`：106
  - `FPPOAdvPCPOBand._compute_boundary_band_shaping`：113
  - `FPPOAdvPCPOBand._band_phi`：151
  - `FPPOAdvPCPOBand.get_feasibility_advantage_GAE`：161
  - `FPPOAdvPCPOBand.get_feasibility_Vs`：176
  - `FPPOAdvPCPOBand.get_surrogate_advantages`：184
  - `FPPOAdvPCPOBand.train`：200

### O/frea/scenario/scenario_policy/rl/fppo_boundary_v2.py

[fppo_boundary_v2.py](D:/work/cug/paper/FREA-main/FREA-main/frea/scenario/scenario_policy/rl/fppo_boundary_v2.py)

SHA256: `a58b3a67dd586afa31238b1c1c2095aefe17927bf32aea55bde5d5cd4f8410da`

- `FPPOBoundaryV2`：19
  - `FPPOBoundaryV2.__init__`：24
  - `FPPOBoundaryV2.set_mode`：48
  - `FPPOBoundaryV2._checkpoint_state`：53
  - `FPPOBoundaryV2._restore_checkpoint`：61
  - `FPPOBoundaryV2.train`：87
- `FPPOAdvV2`：202
- `FPPOAdvBandV2`：206
- `FPPOAdvPCPOV2`：211
- `FPPOAdvPCPOBandV2`：216

### O/frea/scenario/scenario_policy/rl/fppo_adv_pro.py

[fppo_adv_pro.py](D:/work/cug/paper/FREA-main/FREA-main/frea/scenario/scenario_policy/rl/fppo_adv_pro.py)

SHA256: `2165e42dd15bfd0ce117db0f6ffbdb8dd70d763f1dd7476da868935d40db100d`

- `FPPOAdvPro`：17
  - `FPPOAdvPro.__init__`：22
  - `FPPOAdvPro.set_feasibility_policy`：25
  - `FPPOAdvPro.get_feasibility_advantage_GAE`：30
  - `FPPOAdvPro.get_feasibility_Vs`：55
  - `FPPOAdvPro.get_surrogate_advantages`：65
  - `FPPOAdvPro.train`：81

### O/frea/scenario/scenario_policy/rl/fppo_adv_pcpo_pro.py

[fppo_adv_pcpo_pro.py](D:/work/cug/paper/FREA-main/FREA-main/frea/scenario/scenario_policy/rl/fppo_adv_pcpo_pro.py)

SHA256: `a8e588ed21ea9274dd57ae2d890831a1933fee745c9f118f59f478edb517e241`

- `FPPOAdvPCPOPro`：19
  - `FPPOAdvPCPOPro.__init__`：25
  - `FPPOAdvPCPOPro.set_feasibility_policy`：70
  - `FPPOAdvPCPOPro._compute_constraint_g`：75
  - `FPPOAdvPCPOPro._extended_log_barrier`：82
  - `FPPOAdvPCPOPro._compute_constraint_intrinsic_reward`：94
  - `FPPOAdvPCPOPro._compute_boundary_distribution_reward`：102
  - `FPPOAdvPCPOPro._compute_trend_reward`：126
  - `FPPOAdvPCPOPro._estimate_ttc`：148
  - `FPPOAdvPCPOPro._compute_aggressiveness_reward`：169
  - `FPPOAdvPCPOPro.get_feasibility_advantage_GAE`：211
  - `FPPOAdvPCPOPro.get_feasibility_Vs`：236
  - `FPPOAdvPCPOPro.get_surrogate_advantages`：246
  - `FPPOAdvPCPOPro.train`：267

### O/frea/util/boundary_objective.py

[boundary_objective.py](D:/work/cug/paper/FREA-main/FREA-main/frea/util/boundary_objective.py)

SHA256: `f5a289481c2b006819c7a47b9b8b7d01e059234773798dcc36dab05659016cb7`

- `extended_log_barrier`：7
- `cost_gae`：17
- `discounted_cost_statistics`：30
- `constraint_surrogate`：60
- `safe_intrinsic_bonus`：68
- `gaussian_policy_parameters`：77
- `gaussian_kl`：82
- `BoundaryBandReward`：89
  - `BoundaryBandReward.__init__`：91
  - `BoundaryBandReward.parameters`：102
  - `BoundaryBandReward.compute`：117

### O/frea/util/evaluation_v2.py

[evaluation_v2.py](D:/work/cug/paper/FREA-main/FREA-main/frea/util/evaluation_v2.py)

SHA256: `19837613cd83b2a0e9260198f57515656878d1876ce72586107c74b68f5e6fe7`

- `_mean`：5
- `_lookup`：9
- `_actor_value`：15
- `_positive_finite`：27
- `_initial_distance`：35
- `_failed`：61
- `get_route_scores_v2`：67

### O/frea/util/metric_util.py

[metric_util.py](D:/work/cug/paper/FREA-main/FREA-main/frea/util/metric_util.py)

SHA256: `b9fcf4d743c41e1a77d678f9e224e180686b6fbf425dd5d381635b8587884946`

- `cal_out_of_road_length`：18
- `compute_R`：35
- `compute_box2origin_2D`：44
- `get_min_distance_across_boxes`：63
- `create_yaw_rotation_matrix`：73
- `get_relative_transform`：86
- `normalize_angle`：94
- `get_forward_speed_2d`：101
- `get_relative_info`：108
- `form_ego_obs`：116
- `compute_aggressiveness_metrics`：146
- `calculate_boundary_stability`：200
- `calculate_cbv_simplified_score`：238
- `calculate_ego_final_score`：286
- `calculate_cbv_attack_efficiency`：341
- `get_route_scores`：349
- `get_route_scores_legacy_original`：393

### O/frea/util/run_manifest.py

[run_manifest.py](D:/work/cug/paper/FREA-main/FREA-main/frea/util/run_manifest.py)

SHA256: `d497cd73df92fc0bcf30b02c08c5643f1576d8c157830d0d4f59c0d60ffb45c8`

- `file_sha256`：8
- `git_state`：16
- `write_run_manifest`：35

### O/frea/util/logger.py

[logger.py](D:/work/cug/paper/FREA-main/FREA-main/frea/util/logger.py)

SHA256: `32c6a8b3f225d132f1994c9374cd59b17a09e769a5b17c36d386133262239a6f`

- `setup_logger_kwargs`：28
- `is_json_serializable`：58
- `convert_json`：66
- `statistics_scalar`：86
- `colorize`：116
- `colorprint`：130
- `Logger`：134
  - `Logger.__init__`：139
  - `Logger.create_eval_dir`：159
  - `Logger.add_eval_results`：174
  - `Logger.save_eval_results`：181
  - `Logger.print_eval_results`：187
  - `Logger.log`：192
  - `Logger.log_dict`：196
  - `Logger.save_config`：200
  - `Logger.init_video_recorder`：209
  - `Logger.add_frame`：212
  - `Logger.save_video`：215

### O/frea/gym_carla/rollout_buffer.py

[rollout_buffer.py](D:/work/cug/paper/FREA-main/FREA-main/frea/gym_carla/rollout_buffer.py)

SHA256: `d34b164fc64cb1e5ccad558ab4e245eac3f6bc944f8f3341cf31b4e551dcc404`

- `RolloutBuffer`：16
  - `RolloutBuffer.__init__`：21
  - `RolloutBuffer.reset_buffer`：77
  - `RolloutBuffer.process_CBV_data`：118
  - `RolloutBuffer.store`：201
  - `RolloutBuffer.get`：323
  - `RolloutBuffer.check_scenario_id_for_saving`：374
  - `RolloutBuffer.save_feasibility_data`：383

### O/frea/gym_carla/envs/carla_env.py

[carla_env.py](D:/work/cug/paper/FREA-main/FREA-main/frea/gym_carla/envs/carla_env.py)

SHA256: `0796a4e2b65eeaff39af395a9df6dbfcbdd35e54a2270dff1ad5ec19f65f8566`

- `CarlaEnv`：38
  - `CarlaEnv.__init__`：43
  - `CarlaEnv._create_sensors`：119
  - `CarlaEnv._create_scenario`：154
  - `CarlaEnv._run_scenario`：176
  - `CarlaEnv.register_CBV_sensor`：179
  - `CarlaEnv.CBVs_selection`：199
  - `CarlaEnv.reset`：233
  - `CarlaEnv._attach_sensor`：277
  - `CarlaEnv.visualize_actors`：311
  - `CarlaEnv.step_before_tick`：321
  - `CarlaEnv.step_after_tick`：355
  - `CarlaEnv._get_info`：409
  - `CarlaEnv._get_actor_polygons`：449
  - `CarlaEnv._get_obs`：470
  - `CarlaEnv._get_reward`：565
  - `CarlaEnv._get_scenario_reward`：594
  - `CarlaEnv._get_CBVs_terminated`：661
  - `CarlaEnv._get_CBVs_truncated`：674
  - `CarlaEnv.get_ego_collision_status`：691
  - `CarlaEnv._terminal`：705
  - `CarlaEnv._remove_sensor`：708
  - `CarlaEnv._remove_CBV_sensor`：729
  - `CarlaEnv._remove_ego`：736
  - `CarlaEnv._remove_and_clean_CBV`：741
  - `CarlaEnv._reset_variables`：773
  - `CarlaEnv.clean_up`：784

### O/frea/gym_carla/envs/utils.py

[utils.py](D:/work/cug/paper/FREA-main/FREA-main/frea/gym_carla/envs/utils.py)

SHA256: `8e8f787aee927cb17169b9786a4fcd46ab029bc2ea0adf8fdb6f97a56a6659f8`

- `linear_map`：25
- `get_actor_off_road`：30
- `get_closest_CBV_flag`：43
- `process_ego_action`：53
- `get_feasibility_V`：86
- `get_ego_obs`：92
- `get_records`：128
- `draw_trajectory`：194
- `get_ego_min_dis`：219
- `update_goal_CBV_dis`：230
- `get_CBV_ego_reward`：243
- `get_CBV_bv_reward`：257
- `get_locations_nearby_spawn_points`：270
- `find_closest_vehicle`：316
- `get_nearby_vehicles`：335
- `normalize_angle`：364
- `get_forward_speed`：371
- `get_relative_transform`：384
- `get_relative_waypoint_info`：398
- `get_relative_route_info`：416
- `get_relative_info`：457
- `check_CBV_BV_stuck`：480
- `check_interaction`：493
- `get_CBV_candidates`：513
- `get_min_distance_across_bboxes`：564
- `get_distance_across_centers`：575
- `calculate_abs_velocity`：581
- `calculate_abs_acc`：585

### O/frea/scenario/scenario_definition/route_scenario.py

[route_scenario.py](D:/work/cug/paper/FREA-main/FREA-main/frea/scenario/scenario_definition/route_scenario.py)

SHA256: `75de7ccb316ba9114ecedad89cdb9827bda8ce5e0141f7f821d201493b8c70d1`

- `RouteScenario`：40
  - `RouteScenario.__init__`：46
  - `RouteScenario._global_route_to_waypoints`：70
  - `RouteScenario._update_route_and_ego`：81
  - `RouteScenario._estimate_route_timeout`：104
  - `RouteScenario._spawn_ego_vehicle`：119
  - `RouteScenario.get_location_nearby_spawn_points`：139
  - `RouteScenario.initialize_actors`：152
  - `RouteScenario.activate_background_actors`：169
  - `RouteScenario.get_running_status`：177
  - `RouteScenario._create_criteria`：225
  - `RouteScenario._get_distance_to_nearest_stop_line`：244
  - `RouteScenario._get_traffic_light_state`：274
  - `RouteScenario.update_info`：297
  - `RouteScenario.update_ego_info`：370
  - `RouteScenario.clean_up`：448

### O/frea/feasibility/HJ_Reachability.py

[HJ_Reachability.py](D:/work/cug/paper/FREA-main/FREA-main/frea/feasibility/HJ_Reachability.py)

SHA256: `d2709f58c1553f09d71cb2df29d1c6cf55a494a7bcbb118228112e6bb9d95753`

- `HJR`：21
  - `HJR.__init__`：25
  - `HJR.set_mode`：59
  - `HJR.lr_decay`：70
  - `HJR.get_feasibility_Vs`：77
  - `HJR.get_feasibility_Qs`：84
  - `HJR.get_feasibility_advantage`：91
  - `HJR.safe_expectile_loss`：101
  - `HJR.compute_Vh_loss`：105
  - `HJR.compute_Qh_loss`：112
  - `HJR.train`：120
  - `HJR.save_model`：164
  - `HJR.load_model`：178

## 证据限制

- 使用 PDF 全文提取及第3页内存渲染核对；没有向项目写入提取文本或图片。
- 学术 Python 缺 fitz/pypdf，切换到 bundled Python 的 pypdf/pypdfium2；没有安装依赖。
- 没有执行旧文档中的命令，也没有运行旧测试；历史通过记录只作为自述。
- 未逐个加载大型模型/数据，也未检查论文表格对应的实际运行日志。
- 未发现本次搜索范围中的 AGENTS.md；未使用子代理。
