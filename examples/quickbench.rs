use rand::RngCore;
use rand_chacha::rand_core::SeedableRng;
use rand_chacha::ChaCha20Rng;
use reed_solomon_erasure::galois_8::ReedSolomon as RefReedSolomon;
use solana_turbine_simd::SimdReedSolomon;
use std::hint::black_box;
use std::time::Instant;

const SHRED_SIZE: usize = 1228;
const MEASURE_SECS: f64 = 1.0;

fn time_encode<F: FnMut()>(mut f: F, warmup: usize) -> f64 {
    for _ in 0..warmup {
        f();
    }
    let start = Instant::now();
    let mut ops = 0u64;
    loop {
        f();
        ops += 1;
        if ops % 10 == 0 && start.elapsed().as_secs_f64() >= MEASURE_SECS {
            break;
        }
        if ops > 3_000_000 {
            break;
        }
    }
    start.elapsed().as_secs_f64() * 1e6 / ops as f64
}

fn main() {
    println!(
        "arch={} target={}",
        std::env::consts::ARCH,
        std::env::consts::OS
    );
    let mut rng = ChaCha20Rng::seed_from_u64(0x42_1337_BEEF);
    for &(k, m, name) in &[(16usize, 16usize, "16/16"), (32, 32, "32/32"), (64, 64, "64/64")] {
        let data_buffers: Vec<Vec<u8>> = (0..k)
            .map(|_| {
                let mut b = vec![0u8; SHRED_SIZE];
                rng.fill_bytes(&mut b);
                b
            })
            .collect();
        let data_slices: Vec<&[u8]> = data_buffers.iter().map(|v| v.as_slice()).collect();

        let ref_rs = RefReedSolomon::new(k, m).unwrap();
        let mut ref_parity = vec![vec![0u8; SHRED_SIZE]; m];
        let t = time_encode(
            || {
                let mut p: Vec<&mut [u8]> = ref_parity.iter_mut().map(|v| v.as_mut_slice()).collect();
                ref_rs
                    .encode_sep(black_box(&data_slices), black_box(&mut p))
                    .unwrap();
            },
            5,
        );
        println!("{name} canonical_rs_encode: {t:.1} us/op");

        let our_rs = SimdReedSolomon::new(k, m).unwrap();
        let mut scalar_parity = vec![vec![0u8; SHRED_SIZE]; m];
        let t = time_encode(
            || {
                let mut p: Vec<&mut [u8]> = scalar_parity.iter_mut().map(|v| v.as_mut_slice()).collect();
                our_rs
                    .encode_sep_scalar(black_box(&data_slices), black_box(&mut p))
                    .unwrap();
            },
            3,
        );
        println!("{name} solarm_scalar_encode: {t:.1} us/op");

        #[cfg(target_arch = "aarch64")]
        {
            let mut neon_slice = vec![vec![0u8; SHRED_SIZE]; m];
            let t = time_encode(
                || {
                    let mut p: Vec<&mut [u8]> =
                        neon_slice.iter_mut().map(|v| v.as_mut_slice()).collect();
                    our_rs
                        .encode_sep_neon_slice_by_slice(black_box(&data_slices), black_box(&mut p))
                        .unwrap();
                },
                5,
            );
            println!("{name} solarm_neon_slice_encode: {t:.1} us/op");

            let mut neon_direct = vec![vec![0u8; SHRED_SIZE]; m];
            let t = time_encode(
                || {
                    let mut p: Vec<&mut [u8]> =
                        neon_direct.iter_mut().map(|v| v.as_mut_slice()).collect();
                    our_rs
                        .encode_sep_neon(black_box(&data_slices), black_box(&mut p))
                        .unwrap();
                },
                5,
            );
            println!("{name} solarm_neon_direct_encode: {t:.1} us/op");
        }
    }
}
