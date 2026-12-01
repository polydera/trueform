add_executable(trueform_csg_tests
  test_boolean.cpp
  test_expression.cpp
  test_expression_fuzz.cpp
  test_csg_graph.cpp
  test_csg_component_names.cpp
  test_csg_solids.cpp
  test_csg_sheets.cpp
  test_csg_refusal_recovery.cpp
  test_csg_boundary_law.cpp
  test_csg_carve_stack.cpp
  test_census_wave.cpp
  test_csg_attached_flap.cpp
  test_csg_bundle_containment.cpp
  test_csg_domains.cpp
  test_csg_open_fragments.cpp
  test_csg_domain_membership.cpp
  test_csg_tolerance_ladder.cpp
  test_nonmanifold_edge_rings.cpp
  test_make_outer_shell.cpp
  test_selection.cpp
  test_triangulated_csg.cpp
)

target_link_libraries(trueform_csg_tests PRIVATE trueform_test_common)

target_compile_options(trueform_csg_tests PRIVATE
  $<$<CXX_COMPILER_ID:GNU,Clang,AppleClang>:-Wall -Wextra -Wpedantic>
  $<$<CXX_COMPILER_ID:MSVC>:/W3 /wd4244 /wd4267 /wd4458 /wd4701>
)

catch_discover_tests(trueform_csg_tests TEST_PREFIX "csg::")
