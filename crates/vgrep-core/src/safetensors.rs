use std::borrow::Cow;
use std::collections::HashMap;
use std::fs::File;
use std::path::Path;

use half::{bf16, f16};
use memmap2::{Mmap, MmapOptions};
use serde_json::Value;

use crate::error::{Result, VgrepError};

const MAX_HEADER_BYTES: usize = 100 * 1024 * 1024;

#[derive(Debug)]
enum Backing {
    Mmap(Mmap),
    #[cfg(test)]
    Owned(Vec<u8>),
}

impl Backing {
    fn as_bytes(&self) -> &[u8] {
        match self {
            Self::Mmap(mmap) => mmap,
            #[cfg(test)]
            Self::Owned(bytes) => bytes,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum DType {
    F32,
    F16,
    Bf16,
    Other,
}

impl DType {
    fn parse(raw: &str) -> Self {
        match raw {
            "F32" => Self::F32,
            "F16" => Self::F16,
            "BF16" => Self::Bf16,
            _ => Self::Other,
        }
    }

    fn byte_size(self) -> Option<usize> {
        match self {
            Self::F32 => Some(4),
            Self::F16 | Self::Bf16 => Some(2),
            Self::Other => None,
        }
    }
}

#[derive(Debug, Clone)]
struct TensorMeta {
    dtype: DType,
    shape: Vec<usize>,
    begin: usize,
    end: usize,
}

#[derive(Debug)]
pub(crate) struct SafeTensors {
    backing: Backing,
    data_offset: usize,
    tensors: HashMap<String, TensorMeta>,
}

#[allow(unsafe_code)]
fn map_read_only(file: &File, path: &Path) -> Result<Mmap> {
    unsafe { MmapOptions::new().map(file) }.map_err(|e| VgrepError::io(path, e))
}

impl SafeTensors {
    pub(crate) fn open(path: &Path) -> Result<Self> {
        let file = File::open(path).map_err(|e| VgrepError::io(path, e))?;
        let mmap = map_read_only(&file, path)?;
        Self::from_backing(Backing::Mmap(mmap))
    }

    #[cfg(test)]
    pub(crate) fn from_bytes(bytes: Vec<u8>) -> Result<Self> {
        Self::from_backing(Backing::Owned(bytes))
    }

    fn from_backing(backing: Backing) -> Result<Self> {
        let bytes = backing.as_bytes();
        if bytes.len() < 8 {
            return Err(VgrepError::Model(
                "safetensors file smaller than 8-byte header length".into(),
            ));
        }
        let header_len_bytes: [u8; 8] = bytes[..8]
            .try_into()
            .map_err(|_| VgrepError::Model("failed to read safetensors header length".into()))?;
        let header_len_u64 = u64::from_le_bytes(header_len_bytes);
        let header_len = usize::try_from(header_len_u64)
            .map_err(|_| VgrepError::Model("safetensors header length overflow".into()))?;
        if header_len > MAX_HEADER_BYTES {
            return Err(VgrepError::Model(format!(
                "safetensors header length {header_len} exceeds 100 MiB limit"
            )));
        }
        let data_offset = 8usize
            .checked_add(header_len)
            .ok_or_else(|| VgrepError::Model("safetensors data offset overflow".into()))?;
        if data_offset > bytes.len() {
            return Err(VgrepError::Model(
                "safetensors header extends past end of file".into(),
            ));
        }

        let header_json: Value = serde_json::from_slice(&bytes[8..data_offset])
            .map_err(|e| VgrepError::Model(format!("invalid safetensors JSON header: {e}")))?;
        let header_obj = header_json
            .as_object()
            .ok_or_else(|| VgrepError::Model("safetensors header must be a JSON object".into()))?;

        let payload_len = bytes.len() - data_offset;
        let mut tensors = HashMap::with_capacity(header_obj.len());

        for (name, meta_val) in header_obj {
            if name == "__metadata__" {
                continue;
            }
            let meta = parse_tensor_meta(name, meta_val, payload_len)?;
            tensors.insert(name.clone(), meta);
        }

        Ok(Self {
            backing,
            data_offset,
            tensors,
        })
    }

    pub(crate) fn contains(&self, name: &str) -> bool {
        self.tensors.contains_key(name)
    }

    pub(crate) fn shape(&self, name: &str) -> Result<&[usize]> {
        self.tensors
            .get(name)
            .map(|meta| meta.shape.as_slice())
            .ok_or_else(|| VgrepError::Model(format!("missing tensor {name}")))
    }

    pub(crate) fn tensor_f32(
        &self,
        name: &str,
        expected_shape: &[usize],
    ) -> Result<Cow<'_, [f32]>> {
        let meta = self
            .tensors
            .get(name)
            .ok_or_else(|| VgrepError::Model(format!("missing tensor {name}")))?;
        if meta.shape != expected_shape {
            return Err(VgrepError::Model(format!(
                "tensor {name} shape {:?} != expected {:?}",
                meta.shape, expected_shape
            )));
        }
        let slice_bytes =
            &self.backing.as_bytes()[self.data_offset + meta.begin..self.data_offset + meta.end];
        decode_f32_slice(name, meta.dtype, slice_bytes)
    }

    pub(crate) fn tensor_f32_row(
        &self,
        name: &str,
        row: usize,
        expected_shape: &[usize],
    ) -> Result<Cow<'_, [f32]>> {
        if expected_shape.len() != 2 {
            return Err(VgrepError::Model(format!(
                "tensor_f32_row requires 2D shape for {name}"
            )));
        }
        let meta = self
            .tensors
            .get(name)
            .ok_or_else(|| VgrepError::Model(format!("missing tensor {name}")))?;
        if meta.shape != expected_shape {
            return Err(VgrepError::Model(format!(
                "tensor {name} shape {:?} != expected {:?}",
                meta.shape, expected_shape
            )));
        }
        let rows = expected_shape[0];
        let cols = expected_shape[1];
        if row >= rows {
            return Err(VgrepError::Model(format!(
                "tensor {name} row {row} >= rows {rows}"
            )));
        }
        let elem_size = meta
            .dtype
            .byte_size()
            .ok_or_else(|| VgrepError::Model(format!("unsupported dtype for {name}")))?;
        let row_bytes = cols
            .checked_mul(elem_size)
            .ok_or_else(|| VgrepError::Model(format!("tensor {name} row byte overflow")))?;
        let rel_start = row
            .checked_mul(row_bytes)
            .ok_or_else(|| VgrepError::Model(format!("tensor {name} row offset overflow")))?;
        let start = self.data_offset + meta.begin + rel_start;
        let end = start + row_bytes;
        let slice_bytes = &self.backing.as_bytes()[start..end];
        decode_f32_slice(name, meta.dtype, slice_bytes)
    }
}

fn parse_tensor_meta(name: &str, meta_val: &Value, payload_len: usize) -> Result<TensorMeta> {
    let meta_obj = meta_val
        .as_object()
        .ok_or_else(|| VgrepError::Model(format!("tensor {name} metadata must be an object")))?;
    let dtype_str = meta_obj
        .get("dtype")
        .and_then(Value::as_str)
        .ok_or_else(|| VgrepError::Model(format!("tensor {name} missing dtype")))?;
    let dtype = DType::parse(dtype_str);
    let shape_arr = meta_obj
        .get("shape")
        .and_then(Value::as_array)
        .ok_or_else(|| VgrepError::Model(format!("tensor {name} missing shape")))?;
    let mut shape = Vec::with_capacity(shape_arr.len());
    for dim_val in shape_arr {
        let dim_u64 = dim_val
            .as_u64()
            .ok_or_else(|| VgrepError::Model(format!("tensor {name} has non-integer dimension")))?;
        let dim = usize::try_from(dim_u64)
            .map_err(|_| VgrepError::Model(format!("tensor {name} dimension overflows usize")))?;
        shape.push(dim);
    }

    let offsets = meta_obj
        .get("data_offsets")
        .and_then(Value::as_array)
        .ok_or_else(|| VgrepError::Model(format!("tensor {name} missing data_offsets")))?;
    if offsets.len() != 2 {
        return Err(VgrepError::Model(format!(
            "tensor {name} data_offsets must have 2 elements"
        )));
    }
    let begin_u64 = offsets[0]
        .as_u64()
        .ok_or_else(|| VgrepError::Model(format!("tensor {name} begin offset is not u64")))?;
    let end_u64 = offsets[1]
        .as_u64()
        .ok_or_else(|| VgrepError::Model(format!("tensor {name} end offset is not u64")))?;
    let begin = usize::try_from(begin_u64)
        .map_err(|_| VgrepError::Model(format!("tensor {name} begin overflows usize")))?;
    let end = usize::try_from(end_u64)
        .map_err(|_| VgrepError::Model(format!("tensor {name} end overflows usize")))?;
    if begin > end || end > payload_len {
        return Err(VgrepError::Model(format!(
            "tensor {name} offsets [{begin}, {end}] out of payload bounds {payload_len}"
        )));
    }

    if let Some(elem_size) = dtype.byte_size() {
        let elem_count = shape.iter().try_fold(1usize, |acc, &d| acc.checked_mul(d));
        let expected_bytes = elem_count.and_then(|c| c.checked_mul(elem_size));
        if expected_bytes != Some(end - begin) {
            return Err(VgrepError::Model(format!(
                "tensor {name} byte size {} does not match shape/dtype",
                end - begin
            )));
        }
    }

    Ok(TensorMeta {
        dtype,
        shape,
        begin,
        end,
    })
}

fn decode_f32_slice<'a>(name: &str, dtype: DType, slice_bytes: &'a [u8]) -> Result<Cow<'a, [f32]>> {
    match dtype {
        DType::F32 => {
            if let Ok(aligned) = bytemuck::try_cast_slice::<u8, f32>(slice_bytes) {
                Ok(Cow::Borrowed(aligned))
            } else {
                let mut out = Vec::with_capacity(slice_bytes.len() / 4);
                for chunk in slice_bytes.chunks_exact(4) {
                    out.push(f32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]));
                }
                Ok(Cow::Owned(out))
            }
        }
        DType::F16 => {
            let mut out = Vec::with_capacity(slice_bytes.len() / 2);
            for chunk in slice_bytes.chunks_exact(2) {
                out.push(f16::from_le_bytes([chunk[0], chunk[1]]).to_f32());
            }
            Ok(Cow::Owned(out))
        }
        DType::Bf16 => {
            let mut out = Vec::with_capacity(slice_bytes.len() / 2);
            for chunk in slice_bytes.chunks_exact(2) {
                out.push(bf16::from_le_bytes([chunk[0], chunk[1]]).to_f32());
            }
            Ok(Cow::Owned(out))
        }
        DType::Other => Err(VgrepError::Model(format!(
            "unsupported tensor dtype for {name}"
        ))),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn build_safetensors_bytes(header: &str, payload: &[u8]) -> Vec<u8> {
        let mut out = Vec::with_capacity(8 + header.len() + payload.len());
        out.extend_from_slice(&(header.len() as u64).to_le_bytes());
        out.extend_from_slice(header.as_bytes());
        out.extend_from_slice(payload);
        out
    }

    #[test]
    fn loads_valid_f32_and_row_slice() {
        let vals = [1.0_f32, 2.5, -3.25, 4.0, 5.5, 6.0];
        let mut payload = Vec::new();
        for v in vals {
            payload.extend_from_slice(&v.to_le_bytes());
        }
        let header = r#"{"__metadata__":{"format":"pt"},"weight":{"dtype":"F32","shape":[2,3],"data_offsets":[0,24]}}"#;
        let bytes = build_safetensors_bytes(header, &payload);
        let st = SafeTensors::from_bytes(bytes).unwrap();
        let full = st.tensor_f32("weight", &[2, 3]).unwrap();
        assert_eq!(full.as_ref(), &vals);
        let row1 = st.tensor_f32_row("weight", 1, &[2, 3]).unwrap();
        assert_eq!(row1.as_ref(), &[4.0, 5.5, 6.0]);
    }

    #[test]
    fn handles_unaligned_f32_payload_safely() {
        let vals = [1.25_f32, -7.5];
        let mut payload = vec![0_u8];
        for v in vals {
            payload.extend_from_slice(&v.to_le_bytes());
        }
        let header = r#"{"v":{"dtype":"F32","shape":[2],"data_offsets":[1,9]}}"#;
        let bytes = build_safetensors_bytes(header, &payload);
        let st = SafeTensors::from_bytes(bytes).unwrap();
        let got = st.tensor_f32("v", &[2]).unwrap();
        assert_eq!(got.as_ref(), &vals);
    }

    #[test]
    fn rejects_malformed_headers_and_oob_offsets() {
        assert!(SafeTensors::from_bytes(vec![1, 2, 3]).is_err());

        let huge_hdr = (MAX_HEADER_BYTES as u64 + 1).to_le_bytes().to_vec();
        assert!(SafeTensors::from_bytes(huge_hdr).is_err());

        let bad_offset = build_safetensors_bytes(
            r#"{"w":{"dtype":"F32","shape":[2],"data_offsets":[0,8]}}"#,
            &[0; 4],
        );
        assert!(SafeTensors::from_bytes(bad_offset).is_err());

        let bad_shape = build_safetensors_bytes(
            r#"{"w":{"dtype":"F32","shape":[3],"data_offsets":[0,8]}}"#,
            &[0; 8],
        );
        assert!(SafeTensors::from_bytes(bad_shape).is_err());
    }
}
