//! Vendored decoder-only, patched for no_std UEFI. See README note in player.
#![no_std]
#[macro_use]
extern crate alloc;
pub mod core_shim;
pub mod once;
pub mod float_ext;
pub mod bitreader;
pub mod block;
pub mod bvop;
pub mod bvop_field_direct;
pub mod bvop_field_motion;
pub mod bvop_field_predictor;
pub mod bvop_mv;
pub mod bvop_prediction;
pub mod chroma_mv;
pub mod chroma_shape;
pub mod compat;
pub mod data_partition;
pub mod decoder;
pub mod extended_padding;
pub mod field_motion;
pub mod frame_decode;
pub mod framestore;
pub mod gmc;
pub mod half_sample;
pub mod idct;
pub mod interlaced_information;
pub mod interlaced_padding;
pub mod inverse_quant;
pub mod inverse_sadct;
pub mod macroblock;
pub mod mb_quant;
pub mod motion;
pub mod mv_predictor_grid;
pub mod neighbour;
pub mod obmc;
pub mod perspective_warp;
pub mod predictor;
pub mod pvop_mv;
pub mod quantise;
pub mod quarter_sample;
pub mod reconstruct;
pub mod rvlc_arbitration;
pub mod rvlc_recovery;
pub mod rvlc_tables;
pub mod s_gmc_recon;
pub mod sample;
pub mod sample_padding;
pub mod scan;
pub mod sequence;
pub mod short_header;
pub mod sprite;
pub mod sprite_piece;
pub mod static_sprite;
pub mod tcoef_tables;
pub mod texture;
pub mod transform_select;
pub mod variant_rc;
pub mod vector_padding;
pub mod vertical_padding;
pub mod video_packet;
pub mod vol;
pub mod vop;
pub mod vop_decode;
pub mod warp;
pub use bitreader::{BitReader, BitReaderError};
pub use block::BlockAssemblyError;
pub use block::{
    BlockPredictors, DEFAULT_INTRA_QUANT_MATRIX, DEFAULT_NONINTRA_QUANT_MATRIX, InterMacroblock,
    IntraBlockDecode, IntraMacroblock, MacroblockTextureContext, cbpb_pattern_code, de_zigzag,
    decode_b_vop_inter_macroblock, decode_inter_block, decode_inter_macroblock, decode_intra_block,
    decode_intra_block_full, decode_intra_macroblock, intra_quant_matrix, nonintra_quant_matrix,
    pattern_code,
};
pub use bvop::BVopMbParseError;
pub use bvop::{
    BMbTypeTable, BVopMbHeader, BVopMbType, BVopMotionVectors, BVopMvBody,
    decode_b_vop_mb_motion_vectors, default_b_mb_type, parse_b_vop_mb_header, parse_dbquant,
};
pub use bvop_field_direct::{
    ColocatedFutureField, InterlacedDirectMvs, delta as interlaced_direct_delta,
    interlaced_direct_mvs, interlaced_direct_prediction,
};
pub use bvop_field_motion::{
    BVopFieldReferences, FieldMvDeltas, FieldReferenceFlags, FieldSampleMode,
    field_backward_prediction, field_bidirectional_prediction, field_forward_prediction,
};
pub use bvop_field_predictor::{
    FieldMvDirection, FieldPmvBank, PMV_BOT_BWD, PMV_BOT_FWD, PMV_TOP_BWD, PMV_TOP_FWD,
};
pub use bvop_mv::BVopMvDriverError;
pub use bvop_mv::{
    BVopAnchorPlanes, BVopFieldMbDecode, BVopFieldMode, BVopInterlacedAnchor,
    BVopInterlacedDirectMbDecode, BVopInterlacedMb, BVopInterlacedTexturedDecode, BVopMbDecode,
    BVopMbTexturedDecode, BVopMvDriver, BVopTextureParams, CoLocatedAnchor,
    ColocatedFutureFieldMvs,
};
pub use bvop_prediction::{
    BVopMvPair, BVopPredictionMode, BVopSampleMode, MB_LUMA_PIXELS, MB_LUMA_SIDE, MB_SUB_BLOCKS,
    SUB_BLOCK_OFFSETS, SUB_BLOCK_SIDE, average_bidirectional, average_bidirectional_into,
    generate_b_vop_luma_prediction, generate_b_vop_luma_prediction_into, predict_b_vop_macroblock,
    reconstruct_b_vop_macroblock,
};
pub use chroma_mv::ChromaMvError;
pub use chroma_mv::{TABLE_7_10, TABLE_7_11, TABLE_7_12, TABLE_7_13, chroma_mv_from_luma_blocks};
pub use chroma_shape::{
    CHROMA_FIELD_LINES, decimate_chroma_shape, decimate_chroma_shape_interlaced_field,
    decimate_chroma_shape_progressive, decimate_chroma_shape_sample, split_luma_shape_into_fields,
    stack_interlaced_chroma_shape,
};
pub use decoder::{Mpeg4VideoDecoder, StreamDecodeError};
pub use compat::{DecodeOptions, InverseTransformSelection};
pub use data_partition::DataPartitionError;
pub use data_partition::{
    DC_MARKER, DC_MARKER_BITS, DataPartitionedIVop, DataPartitionedMb, DataPartitionedPVop,
    DataPartitionedTexHeader, MOTION_MARKER, MOTION_MARKER_BITS, decode_motion_coding,
    mb_block_layout, parse_data_partitioned_i_vop, parse_data_partitioned_p_vop, use_intra_dc_vlc,
};
pub use extended_padding::{
    BoundaryNeighbours, ExteriorNeighbourPosition, ExteriorPaddingOutcome, extended_padding_chroma,
    extended_padding_luma, extended_padding_macroblock, mid_grey_value,
};
pub use field_motion::{
    FieldMotionVectors, div2_round, field_motion_compensate_one_reference,
    field_motion_compensate_one_reference_qpel, half_pel_chroma_mv_from_qpel, mc,
    reconstruct_field_motion_vectors,
};
pub use frame_decode::FrameDecodeError;
pub use frame_decode::{
    PVopMbContent, SGmcMbContent, assemble_b_vop_frame, assemble_p_vop_frame,
    assemble_s_gmc_vop_frame, decode_i_vop, decode_p_vop,
};
pub use framestore::FrameStore;
pub use framestore::{DecodedFrame, FrameStoreError};
pub use gmc::{
    MB_CHROMA_SIDE as GMC_MB_CHROMA_SIDE, MB_LUMA_SIDE as GMC_MB_LUMA_SIDE, gmc_chroma_prediction,
    gmc_luma_prediction,
};
pub use half_sample::{
    ReferenceVop, fetch_clamped_sample, interpolate_block, interpolate_block_into,
    interpolate_pixel, split_half_pel,
};
pub use idct::{
    BlockTransform, HalfIntegerRounding, idct_8x8, idct_8x8_rounded, idct_saturation_bounds,
    saturate_idct_sample,
};
pub use interlaced_information::{
    DctType, FieldPrediction, FieldReference, InterlacedInfoContext, InterlacedInfoContextError,
    InterlacedInformation, McSel, dct_type_present, field_prediction_present,
    parse_interlaced_information,
};
pub use interlaced_padding::{
    InterlacedBoundaryOutcome, LUMA_FIELD_LINES, PerFieldVerticalPaddingResult,
    interlaced_boundary_padding_luma, per_field_vertical_padding_luma,
};
pub use inverse_quant::{
    InverseQuantContext, inverse_quant_intra_dc, inverse_quant_method1, inverse_quant_method1_coef,
    inverse_quant_method1_no_mismatch, inverse_quant_method2, inverse_quant_method2_coef,
    saturate_fprime, saturation_bounds,
};
pub use macroblock::MacroblockParseError;
pub use macroblock::{DerivedMbType, MacroblockHeader, dquant_value, parse_macroblock_header};
pub use motion::{
    AMV_PIXEL_COUNT, BinaryShapeBlockOpacity, BinaryShapeFourMv, DirectCoLocatedMv, DirectModeMv,
    DirectMvUnits, FieldMvPair, FieldPredCandidate, MotionCodingDeltas, MotionVector,
    MotionVectorDelta, MvMode, PMbMotionVectors, TypeOfMb, averaged_motion_vector,
    decode_field_motion_vector_pair, decode_motion_vector_delta,
    decode_p_macroblock_motion_vectors, decode_p_macroblock_motion_vectors_interlaced,
    decode_p_macroblock_motion_vectors_with_shape, direct_mode_motion_vector,
    direct_mode_reduce_qpel_to_half_pel, motion_coding, predict_field_motion_vector,
    predict_motion_vector, reconstruct_motion_vector,
};
pub use motion::{DirectMvError, MotionParseError};
pub use mv_predictor_grid::MvGridError;
pub use mv_predictor_grid::{
    MbMv, MbMvRecord, MvGrid, gather_field_mv_predictor_candidates, gather_mv_predictor_candidates,
};
pub use neighbour::{
    BlockGridPosition, BlockNeighbour, ChromaPlane, IntraBlockGrid, block_grid_position,
};
pub use obmc::{
    OBMC_H0, OBMC_H1, OBMC_H2, ObmcConfig, ObmcMv, ObmcNeighbourhood, RemoteBlockKind,
    obmc_predict_block,
};
pub use predictor::{
    NeighbourBlock, NeighbourPosition, dc_scaler, default_neighbour_dc, predict_intra_ac_column,
    predict_intra_ac_row, predict_intra_dc, saturate_block, saturate_qf, select_dc_direction,
};
pub use pvop_mv::PvopMvError;
pub use pvop_mv::{
    MvDriver, PvopMbMotion, chroma_mv_for_macroblock, predict_chroma_macroblock,
    predict_inter_macroblock, predict_luma_macroblock, reconstruct_pvop_macroblock,
};
pub use quantise::{
    quantise_intra_dc, quantise_method1_inter, quantise_method1_intra, quantise_method2_inter,
    quantise_method2_intra,
};
pub use quarter_sample::{
    FieldRefView, QPEL_FIR_C, field_mvy_to_field_grid, fir_8tap_clip, half_pel_b, half_pel_c,
    half_pel_d, interpolate_block_qpel, interpolate_block_qpel_field,
    interpolate_block_qpel_field_into, interpolate_block_qpel_into, interpolate_quarter_pixel,
    reduce_qpel_to_half_pel_chroma, split_quarter_pel,
};
pub use reconstruct::{
    BLOCK_SIDE, InterPredictionMacroblock, MACROBLOCK_CHROMA_SIDE, MACROBLOCK_LUMA_SIDE,
    ReconstructedMacroblock, clip_display_sample, reconstruct_inter_block_8x8,
    reconstruct_inter_block_8x8_into, reconstruct_inter_macroblock,
    reconstruct_inter_macroblock_into, reconstruct_intra_block_8x8, reconstruct_intra_macroblock,
};
pub use rvlc_arbitration::{RVLC_THRESHOLD, RvlcArbitration, RvlcArbitrationInput, RvlcStrategy};
pub use rvlc_recovery::{MbBlockLayout, RecoveredMb, RvlcRecovery, recover_video_packet_dct};
pub use s_gmc_recon::{GmcReferencePlanes, gmc_prediction_macroblock, s_gmc_prediction_macroblock};
pub use sample_padding::{
    CHROMA_SIDE as PADDING_CHROMA_SIDE, LUMA_SIDE as PADDING_LUMA_SIDE, SamplePresence,
    ShapeRowState, horizontal_repetitive_padding_chroma, horizontal_repetitive_padding_luma,
    horizontal_repetitive_padding_row,
};
pub use scan::InverseScanError;
pub use scan::{
    DcPredictionDirection, ScanType, events_to_pqf, events_to_qfs, inverse_scan, select_scan_type,
};
pub use sequence::SequenceDecoder;
pub use sprite::SpriteTrajectoryError;
pub use sprite::{
    MAX_GMC_WARPING_POINTS, SpriteTrajectory, decode_sprite_trajectory, decode_warping_mv_code,
};
pub use static_sprite::{
    SpriteMemory, StaticSpriteParams, static_sprite_chroma, static_sprite_luma,
    static_sprite_luma_macroblock,
};
pub use texture::TextureParseError;
pub use texture::{
    AcEvent, DcComponent, IntraDcDifferential, TcoefTable, decode_ac_event, decode_ac_event_rvlc,
    decode_ac_event_short_video_header, decode_ac_events, decode_ac_events_rvlc,
    decode_ac_events_short_video_header, decode_intra_dc,
};
pub use transform_select::{
    InverseTransform, SHAPE_RECTANGULAR, TransformSelection, inverse_transform_block,
    select_and_inverse_transform, select_transform,
};
pub use vector_padding::VectorPaddingError;
pub use vector_padding::{
    BlockTransparency, LUMA_BLOCKS_PER_MB, MacroblockPaddingMode, pad_macroblock_vectors,
};
pub use vertical_padding::{
    ColumnState, vertical_repetitive_padding_chroma, vertical_repetitive_padding_column,
    vertical_repetitive_padding_luma,
};
pub use video_packet::VideoPacketParseError;
pub use video_packet::{
    VideoPacketContext, VideoPacketHeader, consume_next_resync_marker, macroblock_number_bit_width,
    parse_video_packet_header, probe_resync_marker, resync_marker_length, total_macroblocks,
};
pub use vol::{
    AspectRatio, SpriteEnable, SpriteGeometry, SpriteWarpingAccuracy, VbvParameters,
    VolControlParameters, VolHeader, VolParseError,
};
pub use vol::{
    ColourDescription, VIDEO_OBJECT_LAYER_START_CODE_MAX, VIDEO_OBJECT_LAYER_START_CODE_MIN,
    VIDEO_OBJECT_START_CODE_MAX, VIDEO_OBJECT_START_CODE_MIN, VISUAL_OBJECT_SEQUENCE_END_CODE,
    VISUAL_OBJECT_SEQUENCE_START_CODE, VISUAL_OBJECT_START_CODE, VideoSignalType,
    VisualObjectHeader, parse_video_object_layer, parse_visual_object_header,
    parse_visual_object_sequence_header,
};
pub use vop::{
    GROUP_OF_VOP_START_CODE, GovHeader, TimeCode, VOP_START_CODE, VopContext, VopHeader,
    parse_group_of_vop_header, parse_video_object_plane_header, parse_vop_header_body,
};
pub use vop::{VopCodingType, VopParseError};
pub use vop_decode::VopDecodeError;
pub use vop_decode::{
    decode_b_vop_macroblocks, decode_i_vop_macroblocks, decode_p_vop_macroblocks,
    decode_s_gmc_vop_macroblocks, vop_mb_dimensions,
};
pub use warp::{WarpGeometry, div_sdr};
