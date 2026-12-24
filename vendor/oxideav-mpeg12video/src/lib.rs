//! Vendored decoder-only, patched for no_std UEFI. See README note in player.
#![no_std]
#[macro_use]
extern crate alloc;
pub mod core_shim;
pub mod once;
pub mod float_ext;
pub mod add_coefficients;
pub mod block_dc;
pub mod coded_block_pattern;
pub mod combine_predictions;
pub mod copyright_extension;
pub mod data_partitioning;
pub mod dct_coeff;
pub mod dequantize;
pub mod dual_prime;
pub mod extension_and_user_data;
pub mod forming_predictions;
pub mod frame_assembly;
pub mod gop_header;
pub mod idct;
pub mod inter_reconstruction;
pub mod macroblock_modes;
pub mod macroblock_pipeline;
pub mod macroblock_type;
pub mod mb_address_increment;
pub mod motion_vector;
pub mod motion_vector_selection;
pub mod mpeg1_block_decoder;
pub mod mpeg1_motion_vector;
pub mod mpeg1_picture;
pub mod mpeg1_reconstruct;
pub mod mpeg2_block_dc;
pub mod mpeg2_block_decoder;
pub mod mpeg2_dct_coeff;
pub mod mpeg2_dequantize;
pub mod mpeg2_inverse_scan;
pub mod mpeg2_macroblock_blocks;
pub mod picture_display_extension;
pub mod picture_header;
pub mod picture_reconstruction;
pub mod picture_spatial_scalable_extension;
pub mod picture_temporal_scalable_extension;
pub mod pmv;
pub mod quant_matrix_extension;
pub mod quantizer_scale;
pub mod sequence_display_extension;
pub mod sequence_display_order;
pub mod sequence_extension;
pub mod sequence_header;
pub mod sequence_scalable_extension;
pub mod skipped_macroblock;
pub mod slice_header;
pub mod slice_macroblock_walk;
pub mod snr_coefficient_addition;
pub mod spatial_prediction_picture;
pub mod spatial_resampling;
pub mod spatial_temporal_combine;
pub mod vbv;
pub mod video_sequence;
pub use data_partitioning::{
    decode_data_partitioned, merge_data_partitions, split_data_partitions,
};
pub use frame_assembly::{FrameBuffer, IntraDecodeContext, IntraPictureParams, Plane};
pub use inter_reconstruction::InterError;
pub use mpeg1_picture::Mpeg1PictureParams;
pub use picture_header::PictureCodingType;
pub use sequence_extension::ChromaFormat;
pub use video_sequence::{
    DecodedFrame, SequenceDecoder, decode_video_sequence, display_indices_from_coded_pictures,
    display_indices_from_temporal_references, verify_display_order,
    verify_display_order_with_types,
};
pub use add_coefficients::{
    add_intra_block, add_prediction_and_coefficients, add_prediction_and_coefficients_in_place,
    saturate as saturate_decoded_sample,
};
pub use block_dc::{
    DcCoefficient, DcComponent, INVERSE_SCAN, MAX_DC_SIZE, SCAN, encode_dc_coefficient,
};
pub use coded_block_pattern::{CodedBlockPattern, encode_cbp420};
pub use combine_predictions::{
    PredictionDirection, average_dual_prime_predictions, average_predictions,
    average_predictions_in_place, combine_directional_predictions,
};
pub use copyright_extension::{COPYRIGHT_EXTENSION_ID, CopyrightExtension};
pub use dct_coeff::{
    CoefficientPosition, DctCoeff, DctCoeffStep, MAX_LEVEL_MAG, MAX_RUN,
    encode_dct_coeff as encode_mpeg1_dct_coeff, encode_end_of_block as encode_mpeg1_end_of_block,
};
pub use dequantize::{
    DC_PREDICTOR_RESET, DCT_RECON_MAX, DCT_RECON_MIN, DEFAULT_INTRA_QUANT, DEFAULT_NON_INTRA_QUANT,
    IntraBlockKind, IntraDcPredictors, dequantize_intra_block, dequantize_non_intra_block,
    finalise_intra_macroblock,
};
pub use extension_and_user_data::{
    ExtensionAndUserData, ExtensionLocation, USER_DATA_START_CODE, UserData,
};
pub use dual_prime::{
    DerivedDualPrimeVector, DualPrimePicture, FieldParity, derive_all as derive_dual_prime_all,
    derive_opposite_parity_vector as derive_dual_prime_vector, dual_prime_picture, e_offset,
    m_factor,
};
pub use forming_predictions::{
    BlockSize, BoundaryMode, ComponentSplit, FieldReference, HalfPattern, ReferencePlane,
    SplitVector, predict_block, predict_field_block, predict_field_sample, predict_sample,
    split_component, split_reconstructed, split_vector,
};
pub use frame_assembly::{
    BlockPlacement, assemble_frame_from_fields, block_placement, chroma_shift,
    decode_intra_picture, decode_intra_picture_with_matrices, place_intra_block,
    place_intra_macroblock,
};
pub use gop_header::{
    GROUP_START_CODE, Mpeg2Gop, TimeCode, nominal_pictures_per_second, write_gop_header,
};
pub use idct::{
    F_INPUT_MAX, F_INPUT_MIN, F_OUTPUT_MAX, F_OUTPUT_MIN, idct_8x8, idct_8x8_from_i32,
    idct_candidate_f64, idct_reference_f64, saturate_input as saturate_idct_input,
    saturate_output as saturate_idct_output,
};
pub use inter_reconstruction::{
    FieldBasedMotion, FieldPicture16x8Motion, FieldPictureMotion, FrameMotion, MotionVectorPel,
    ReferenceFrames, ResidualBlock, predict_field_based_macroblock_planes,
    predict_field_picture_16x8_macroblock_planes, predict_field_picture_macroblock_planes,
    predict_frame_macroblock_planes, reconstruct_field_based_macroblock,
    reconstruct_field_picture_16x8_macroblock, reconstruct_field_picture_macroblock,
    reconstruct_inter_macroblock,
};
pub use macroblock_modes::{
    MacroblockModesContext, MacroblockModesTail, MotionType, MvFormat, PredictionType,
    SpatialTemporalWeight,
};
pub use macroblock_pipeline::{
    BlockInputs, DecodedBlock, MacroblockKind, PipelineError, blocks_per_macroblock,
    decode_block as pipeline_decode_block, decode_macroblock as pipeline_decode_macroblock,
};
pub use macroblock_type::{MacroblockType, MacroblockTypeTable};
pub use mb_address_increment::{
    MbAddressIncrement, MbAddressIncrementContext, encode_mb_address_increment,
};
pub use motion_vector::{
    MotionVector, MotionVectorEntry, MotionVectors, MotionVectorsContext, MotionVectorsKind,
    encode_dmvector, encode_motion_component, encode_motion_vector, split_delta,
};
pub use motion_vector_selection::{
    MacroblockPrediction, PredictionOp, PredictionRegion, ReferenceTarget, select_predictions,
};
pub use mpeg1_motion_vector::{Mpeg1MotionDirection, Mpeg1MotionVector};
pub use mpeg1_reconstruct::{
    Mpeg1FrameMvContext, Mpeg1Predictor, Mpeg1ReconstructedMv, reconstruct as mpeg1_reconstruct,
    reconstruct_absent as mpeg1_reconstruct_absent, reconstruct_zero as mpeg1_reconstruct_zero,
};
pub use mpeg2_block_dc::{
    ColourComponent as Mpeg2ColourComponent, DcCoefficient as Mpeg2DcCoefficient,
    DcComponent as Mpeg2DcComponent, DcPredictors as Mpeg2DcPredictors,
    MAX_DC_SIZE as MPEG2_MAX_DC_SIZE, dc_pred_reset_value as mpeg2_dc_pred_reset_value,
    decode_dc_block as mpeg2_decode_dc_block, encode_intra_dc as mpeg2_encode_intra_dc,
    qfs_zero_max as mpeg2_qfs_zero_max,
};
pub use mpeg2_block_decoder::{
    BlockContext as Mpeg2BlockContext, DecodedBlock as Mpeg2DecodedBlock,
    decode_block as mpeg2_decode_block,
};
pub use mpeg2_dct_coeff::{
    CoefficientPosition as Mpeg2CoefficientPosition, DctCoeff as Mpeg2DctCoeff,
    DctCoeffStep as Mpeg2DctCoeffStep, ESCAPE_SIGNED_LEVEL_MAX as MPEG2_ESCAPE_SIGNED_LEVEL_MAX,
    ESCAPE_SIGNED_LEVEL_MIN as MPEG2_ESCAPE_SIGNED_LEVEL_MIN, MAX_RUN as MPEG2_DCT_MAX_RUN,
    TableSelection as Mpeg2VlcTable, encode_dct_coeff as mpeg2_encode_dct_coeff,
    encode_end_of_block as mpeg2_encode_end_of_block,
};
pub use mpeg2_dequantize::{
    BlockCoding as Mpeg2BlockCoding, Component as Mpeg2Component, DEFAULT_INTRA_WEIGHT,
    DEFAULT_NON_INTRA_WEIGHT, F_SATURATION_MAX, F_SATURATION_MIN, QUANTISER_SCALE_LINEAR,
    QUANTISER_SCALE_NONLINEAR, intra_dc_mult, intra_dc_mult_from_extension,
    inverse_quantise_block as mpeg2_inverse_quantise_block, quantiser_scale,
    saturate as mpeg2_saturate, select_weighting_matrix_index, sign as mpeg2_sign,
};
pub use mpeg2_inverse_scan::{
    ALTERNATE_INVERSE_SCAN as MPEG2_ALTERNATE_INVERSE_SCAN, ALTERNATE_SCAN as MPEG2_ALTERNATE_SCAN,
    ZIGZAG_INVERSE_SCAN as MPEG2_ZIGZAG_INVERSE_SCAN,
    apply_inverse_scan as mpeg2_apply_inverse_scan, inverse_scan_table as mpeg2_inverse_scan_table,
    place_coefficient as mpeg2_place_coefficient, scan_table as mpeg2_scan_table,
};
pub use mpeg2_macroblock_blocks::{
    DEFAULT_WEIGHT_MATRICES as MPEG2_DEFAULT_WEIGHT_MATRICES,
    DecodedBlock as Mpeg2MacroblockDecodedBlock,
    MacroblockBlockContext as Mpeg2MacroblockBlockContext,
    block_component as mpeg2_block_component, block_count as mpeg2_block_count,
    decode_macroblock_blocks as mpeg2_decode_macroblock_blocks,
};
pub use picture_display_extension::{
    FieldUsage, FrameCentreOffset, FrameCentreOffsetDriver, FrameCentreOffsetState,
    MAX_FRAME_CENTRE_OFFSETS, PICTURE_DISPLAY_EXTENSION_ID, PictureDisplayContext,
    PictureDisplayExtension, number_of_frame_centre_offsets,
};
pub use picture_header::{
    Mpeg2PictureHeader, PICTURE_CODING_EXTENSION_ID, PICTURE_START_CODE, PictureCodingExtension,
    PictureStructure,
};
pub use picture_reconstruction::{
    PicturePredictionParams, decode_field_picture, decode_field_picture_with_matrices,
    decode_inter_picture, decode_inter_picture_with_matrices, decode_inter_picture_with_threads,
};
pub use picture_spatial_scalable_extension::{
    PICTURE_SPATIAL_SCALABLE_EXTENSION_ID, PictureSpatialScalableExtension,
};
pub use picture_temporal_scalable_extension::{
    PICTURE_TEMPORAL_SCALABLE_EXTENSION_ID, PictureReferences, PictureTemporalScalableExtension,
    ReferenceSource,
};
pub use pmv::{
    Component, Direction, Pmv, PmvUpdateContext, PmvUpdateOutcome, ReconstructedComponent,
    ScaledMotionVector, VectorIndex, apply_spatial_temporal_reset, compute_delta,
    decode_motion_vector, reconstruct_component, reconstruct_motion_vector, scale_chroma,
    update_predictors, vector_range,
};
pub use quant_matrix_extension::{
    QUANT_MATRIX_EXTENSION_ID, QuantMatrixDriver, QuantMatrixExtension, QuantiserMatrixPayload,
    QuantiserMatrixState,
};
pub use quantizer_scale::{QUANTIZER_SCALE_MAX, QUANTIZER_SCALE_MIN, QuantizerScale};
pub use sequence_display_extension::{
    ColourDescription, SEQUENCE_DISPLAY_EXTENSION_ID, SequenceDisplayExtension, VideoFormat,
};
pub use sequence_display_order::{Requirement, SequenceDisplayOrderDriver};
pub use sequence_extension::{
    EXTENSION_START_CODE, Mpeg2Sequence, Mpeg2SequenceExtension, SEQUENCE_EXTENSION_ID,
};
pub use sequence_header::{AspectRatio, Mpeg2SequenceHeader, SEQUENCE_HEADER_CODE};
pub use sequence_scalable_extension::{
    SEQUENCE_SCALABLE_EXTENSION_ID, ScalableMode, SequenceScalableExtension,
    SpatialScalabilityParams, TemporalScalabilityParams,
};
pub use skipped_macroblock::{
    SkippedMacroblock, SkippedMacroblockContext, SkippedMotionVector,
    apply_to_pmv as skipped_macroblock_apply_to_pmv, describe_skipped_macroblock,
};
pub use slice_header::{
    SLICE_VERTICAL_POSITION_MAX, SLICE_VERTICAL_POSITION_MIN, SliceContext, SliceHeader,
};
pub use slice_macroblock_walk::{
    MacroblockRecord, PAST_INTRA_ADDRESS_RESET, ReconstructedMotionVectors, ReconstructedVector,
    SliceMotionRecord, SliceMotionWalk, SliceWalk, SliceWalkContext,
    reconstruct_record_motion_vectors, reconstruct_slice_motion_vectors, walk_slice, walk_slice_at,
};
pub use snr_coefficient_addition::{
    CoeffBlock, add_layer_block, add_layer_chroma_simulcast, simulcast_dc_predictor_block,
};
pub use spatial_prediction_picture::{SpatialPredictionPicture, spatial_prediction_picture};
pub use spatial_resampling::{
    Field as ResampleField, Plane as ResamplePlane, ResampleParams, UpsampleCase, deinterlace,
    horizontal_resample, reinterlace, resample_progressive, upsample_spatial_prediction,
    vertical_resample,
};
pub use spatial_temporal_combine::{
    SpatialWeight, combine_field_interleaved, combine_macroblock_spatial_temporal,
    combine_spatial_temporal, combine_uniform, extract_colocated_spatial,
};

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Error { InvalidBitstream(&'static str), ShortHeader, NotImplemented }
impl core::fmt::Display for Error {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        match self {
            Self::InvalidBitstream(d) => write!(f, "mpeg12video: invalid bitstream: {d}"),
            Self::ShortHeader => write!(f, "mpeg12video: short header"),
            Self::NotImplemented => write!(f, "mpeg12video: feature not implemented"),
        }
    }
}
impl From<inter_reconstruction::InterError> for Error {
    fn from(err: inter_reconstruction::InterError) -> Self {
        use inter_reconstruction::InterError;
        match err {
            InterError::UnsupportedPredictionMode => Error::NotImplemented,
            InterError::MissingForwardReference => Error::InvalidBitstream("forward prediction without a forward reference"),
            InterError::MissingBackwardReference => Error::InvalidBitstream("backward prediction without a backward reference"),
            InterError::ReferenceGeometryMismatch => Error::InvalidBitstream("reference frame geometry mismatch"),
            InterError::InvalidBlockIndex => Error::InvalidBitstream("residual block_index out of range"),
        }
    }
}
pub type Result<T> = core::result::Result<T, Error>;
