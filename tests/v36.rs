//! Tests written alongside the 0.49 type-architecture refactor
//! (`tests/v36/*.rs`): one file per workstream.  Every reference value
//! cites the oracle call that produced it.

#[path = "perf_assert/mod.rs"]
mod perf_assert;
#[path = "v36/v36_b1_definite.rs"]
mod v36_b1_definite;
#[path = "v36/v36_b2_limits.rs"]
mod v36_b2_limits;
#[path = "v36/v36_b3_canon_solve.rs"]
mod v36_b3_canon_solve;
#[path = "v36/v36_s14c_residue.rs"]
mod v36_s14c_residue;
#[path = "v36/v36_s14d_assume.rs"]
mod v36_s14d_assume;
#[path = "v36/v36_s14e_solve.rs"]
mod v36_s14e_solve;
#[path = "v36/v36_s14f1_constants.rs"]
mod v36_s14f1_constants;
#[path = "v36/v36_s14f2_limits.rs"]
mod v36_s14f2_limits;
#[path = "v36/v36_s14f3_definite.rs"]
mod v36_s14f3_definite;
#[path = "v36/v36_s14f4_solve.rs"]
mod v36_s14f4_solve;
#[path = "v36/v36_s14f5_matrix_ode.rs"]
mod v36_s14f5_matrix_ode;
#[path = "v36/v36_s15g1_undefined.rs"]
mod v36_s15g1_undefined;
#[path = "v36/v36_s15g2_solve.rs"]
mod v36_s15g2_solve;
#[path = "v36/v36_s15g3_quadrature.rs"]
mod v36_s15g3_quadrature;
#[path = "v36/v36_s15g4_float_evidence.rs"]
mod v36_s15g4_float_evidence;
#[path = "v36/v36_s15g5_conventions.rs"]
mod v36_s15g5_conventions;
#[path = "v36/v36_s15h1_infinity.rs"]
mod v36_s15h1_infinity;
#[path = "v36/v36_s15h2_evalf.rs"]
mod v36_s15h2_evalf;
#[path = "v36/v36_s15h3_integration.rs"]
mod v36_s15h3_integration;
#[path = "v36/v36_s15h4_constants.rs"]
mod v36_s15h4_constants;
#[path = "v36/v36_s15h5_float_evidence.rs"]
mod v36_s15h5_float_evidence;
#[path = "v36/v36_s15j1_solve.rs"]
mod v36_s15j1_solve;
#[path = "v36/v36_s15j2_summation.rs"]
mod v36_s15j2_summation;
#[path = "v36/v36_s15j3_evalf.rs"]
mod v36_s15j3_evalf;
#[path = "v36/v36_s15j4_float_evidence.rs"]
mod v36_s15j4_float_evidence;
#[path = "v36/v36_s15j5_integration.rs"]
mod v36_s15j5_integration;
#[path = "v36/v36_s15k1_silent.rs"]
mod v36_s15k1_silent;
#[path = "v36/v36_s15k2_products.rs"]
mod v36_s15k2_products;
#[path = "v36/v36_s15k3_stats.rs"]
mod v36_s15k3_stats;
#[path = "v36/v36_s15k4_functions.rs"]
mod v36_s15k4_functions;
#[path = "v36/v36_s15k5_integration.rs"]
mod v36_s15k5_integration;
#[path = "v36/v36_s15l1_fuzz_stats.rs"]
mod v36_s15l1_fuzz_stats;
#[path = "v36/v36_s15l2_families.rs"]
mod v36_s15l2_families;
#[path = "v36/v36_s15l3_tests.rs"]
mod v36_s15l3_tests;
#[path = "v36/v36_s15l4_models.rs"]
mod v36_s15l4_models;
#[path = "v36/v36_s15l5_numerics.rs"]
mod v36_s15l5_numerics;
#[path = "v36/v36_s15m1_value_class.rs"]
mod v36_s15m1_value_class;
#[path = "v36/v36_s15m2_divisors.rs"]
mod v36_s15m2_divisors;
#[path = "v36/v36_s15m3_alloc.rs"]
mod v36_s15m3_alloc;
#[path = "v36/v36_s15m4_perf.rs"]
mod v36_s15m4_perf;
#[path = "v36/v36_s15m5_values.rs"]
mod v36_s15m5_values;
#[path = "v36/v36_s15n1_limit_power.rs"]
mod v36_s15n1_limit_power;
#[path = "v36/v36_s15n2_fuzz.rs"]
mod v36_s15n2_fuzz;
#[path = "v36/v36_s15p1_evalf.rs"]
mod v36_s15p1_evalf;
#[path = "v36/v36_s15p2_limits.rs"]
mod v36_s15p2_limits;
#[path = "v36/v36_s15p3_queues.rs"]
mod v36_s15p3_queues;
#[path = "v36/v36_s15p4_stats.rs"]
mod v36_s15p4_stats;
#[path = "v36/v36_s15p5_functions.rs"]
mod v36_s15p5_functions;
#[path = "v36/v36_s15q1_silent.rs"]
mod v36_s15q1_silent;
#[path = "v36/v36_s15q2_stats.rs"]
mod v36_s15q2_stats;
#[path = "v36/v36_s15q3_consistency.rs"]
mod v36_s15q3_consistency;
#[path = "v36/v36_s15q4_perf.rs"]
mod v36_s15q4_perf;
#[path = "v36/v36_s15q5_functions.rs"]
mod v36_s15q5_functions;
#[path = "v36/v36_s15r1_zero_powers.rs"]
mod v36_s15r1_zero_powers;
#[path = "v36/v36_s15r2_limits.rs"]
mod v36_s15r2_limits;
#[path = "v36/v36_s15r3_bounds.rs"]
mod v36_s15r3_bounds;
#[path = "v36/v36_s15r4_values.rs"]
mod v36_s15r4_values;
#[path = "v36/v36_s15r5_stats.rs"]
mod v36_s15r5_stats;
#[path = "v36/v36_s16_fuzz_findings.rs"]
mod v36_s16_fuzz_findings;
#[path = "v36/v36_s16r6_slow.rs"]
mod v36_s16r6_slow;
#[path = "v36/v36_s17a_transforms.rs"]
mod v36_s17a_transforms;
#[path = "v36/v36_s17b_sets.rs"]
mod v36_s17b_sets;
#[path = "v36/v36_s17b_spectrum.rs"]
mod v36_s17b_spectrum;
#[path = "v36/v36_s17c_review_findings.rs"]
mod v36_s17c_review_findings;
#[path = "v36/v36_s17n1_zeros.rs"]
mod v36_s17n1_zeros;
#[path = "v36/v36_s18_issue8.rs"]
mod v36_s18_issue8;
#[path = "v36/v36_s18b_numeric.rs"]
mod v36_s18b_numeric;
#[path = "v36/v36_s18c_matrices.rs"]
mod v36_s18c_matrices;
#[path = "v36/v36_s18d_calculus.rs"]
mod v36_s18d_calculus;
#[path = "v36/v36_s18e_core.rs"]
mod v36_s18e_core;
#[path = "v36/v36_s18f_stats.rs"]
mod v36_s18f_stats;
#[path = "v36/v36_s18g_deciders.rs"]
mod v36_s18g_deciders;
#[path = "v36/v36_s18h_fuzz_findings.rs"]
mod v36_s18h_fuzz_findings;
#[path = "v36/v36_s18j_betainc.rs"]
mod v36_s18j_betainc;
#[path = "v36/v36_s18k_quantiles.rs"]
mod v36_s18k_quantiles;
#[path = "v36/v36_s18l_integrate.rs"]
mod v36_s18l_integrate;
#[path = "v36/v36_s18m_order.rs"]
mod v36_s18m_order;
#[path = "v36/v36_s18q_quadrature.rs"]
mod v36_s18q_quadrature;
#[path = "v36/v36_s19b_budget.rs"]
mod v36_s19b_budget;
#[path = "v36/v36_s19c_limits.rs"]
mod v36_s19c_limits;
#[path = "v36/v36_s19d_inequalities.rs"]
mod v36_s19d_inequalities;
#[path = "v36/v36_s19e_sums.rs"]
mod v36_s19e_sums;
#[path = "v36/v36_s19f_distributions.rs"]
mod v36_s19f_distributions;
#[path = "v36/v36_s19g_matrices.rs"]
mod v36_s19g_matrices;
#[path = "v36/v36_s19i_issue10.rs"]
mod v36_s19i_issue10;
#[path = "v36/v36_s19n_num.rs"]
mod v36_s19n_num;
#[path = "v36/v36_s19q_quadrature.rs"]
mod v36_s19q_quadrature;
#[path = "v36/v36_s19r_f64_integrands.rs"]
mod v36_s19r_f64_integrands;
#[path = "v36/v36_s20a_region.rs"]
mod v36_s20a_region;
#[path = "v36/v36_s20b_checkpoints.rs"]
mod v36_s20b_checkpoints;
#[path = "v36/v36_s20e_symbols.rs"]
mod v36_s20e_symbols;
#[path = "v36/v36_s20h_zeros.rs"]
mod v36_s20h_zeros;
#[path = "v36/v36_s20p_proofs.rs"]
mod v36_s20p_proofs;
#[path = "v36/v36_s20r_errors.rs"]
mod v36_s20r_errors;
#[path = "v36/v36_s20s_slow.rs"]
mod v36_s20s_slow;
#[path = "v36/v36_s20t_truth.rs"]
mod v36_s20t_truth;
#[path = "v36/v36_s20u_units.rs"]
mod v36_s20u_units;
#[path = "v36/v36_s20v_symbol.rs"]
mod v36_s20v_symbol;
#[path = "v36/v36_s20x_textbook.rs"]
mod v36_s20x_textbook;
#[path = "v36/v36_s21c_dimensions.rs"]
mod v36_s21c_dimensions;
#[path = "v36/v36_s21i_table.rs"]
mod v36_s21i_table;
#[path = "v36/v36_s21t_triage.rs"]
mod v36_s21t_triage;
#[path = "v36/v36_s22a_solve.rs"]
mod v36_s22a_solve;
#[path = "v36/v36_s22b_integrate.rs"]
mod v36_s22b_integrate;
#[path = "v36/v36_s22d_ode.rs"]
mod v36_s22d_ode;
#[path = "v36/v36_s22e_sound.rs"]
mod v36_s22e_sound;
#[path = "v36/v36_s22f_numint.rs"]
mod v36_s22f_numint;
#[path = "v36/v36_s22g_laws.rs"]
mod v36_s22g_laws;
#[path = "v36/v36_s22p_proofs.rs"]
mod v36_s22p_proofs;
#[path = "v36/v36_s23a_symbols.rs"]
mod v36_s23a_symbols;
#[path = "v36/v36_s23b_calculus.rs"]
mod v36_s23b_calculus;
#[path = "v36/v36_s24a_certificates.rs"]
mod v36_s24a_certificates;
#[path = "v36/v36_s24b_codegen.rs"]
mod v36_s24b_codegen;
#[path = "v36/v36_s24c_text.rs"]
mod v36_s24c_text;
#[path = "v36/v36_s24d_ntheory.rs"]
mod v36_s24d_ntheory;
#[path = "v36/v36_s24n_numbers.rs"]
mod v36_s24n_numbers;
#[path = "v36/v36_s25a_sizes.rs"]
mod v36_s25a_sizes;
#[path = "v36/v36_s25b_calc.rs"]
mod v36_s25b_calc;
#[path = "v36/v36_s25c_stats.rs"]
mod v36_s25c_stats;
#[path = "v36/v36_s25d_budget.rs"]
mod v36_s25d_budget;
#[path = "v36/v36_s25e_repair.rs"]
mod v36_s25e_repair;
#[path = "v36/v36_s25f_poly.rs"]
mod v36_s25f_poly;
#[path = "v36/v36_s25g_decomp.rs"]
mod v36_s25g_decomp;
#[path = "v36/v36_s25h_rec_rules.rs"]
mod v36_s25h_rec_rules;
#[path = "v36/v36_s25i_ode.rs"]
mod v36_s25i_ode;
#[path = "v36/v36_s25j_sound.rs"]
mod v36_s25j_sound;
#[path = "v36/v36_w10_poly.rs"]
mod v36_w10_poly;
#[path = "v36/v36_w10b_domains.rs"]
mod v36_w10b_domains;
#[path = "v36/v36_w10c_domains.rs"]
mod v36_w10c_domains;
#[path = "v36/v36_w11_evalf.rs"]
mod v36_w11_evalf;
#[path = "v36/v36_w11b_evalf.rs"]
mod v36_w11b_evalf;
#[path = "v36/v36_w12_perf.rs"]
mod v36_w12_perf;
#[path = "v36/v36_w1_ids.rs"]
mod v36_w1_ids;
#[path = "v36/v36_w2_truth.rs"]
mod v36_w2_truth;
#[path = "v36/v36_w3_solve.rs"]
mod v36_w3_solve;
#[path = "v36/v36_w3b_solve.rs"]
mod v36_w3b_solve;
#[path = "v36/v36_w3c_solve.rs"]
mod v36_w3c_solve;
#[path = "v36/v36_w4_numerics.rs"]
mod v36_w4_numerics;
#[path = "v36/v36_w5_func.rs"]
mod v36_w5_func;
#[path = "v36/v36_w6_facets.rs"]
mod v36_w6_facets;
#[path = "v36/v36_w6b_codegen.rs"]
mod v36_w6b_codegen;
#[path = "v36/v36_w6c_lib.rs"]
mod v36_w6c_lib;
#[path = "v36/v36_w6d_funcs.rs"]
mod v36_w6d_funcs;
#[path = "v36/v36_w7_nodes.rs"]
mod v36_w7_nodes;
#[path = "v36/v36_w8_truth.rs"]
mod v36_w8_truth;
#[path = "v36/v36_w8b_deciders.rs"]
mod v36_w8b_deciders;
#[path = "v36/v36_w8c_truth.rs"]
mod v36_w8c_truth;
#[path = "v36/v36_w9_budgets.rs"]
mod v36_w9_budgets;
