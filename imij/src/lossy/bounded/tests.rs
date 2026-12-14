#[cfg(all(test, feature = "std", feature = "encode"))]
mod session_terminal_tests {
    use super::super::*;
    use crate::parse::payload::ready;
    use crate::stream_encode::StreamEncodeError;
    use crate::stream_encode::spool::REPLAY_BYTES;

    #[derive(Debug, PartialEq, Eq)]
    enum Access {
        Read(u64, usize),
        Write(u64, usize),
    }

    struct ReplayIo {
        scratch: Vec<u8>,
        output: Vec<u8>,
        accesses: Vec<Access>,
        reads: usize,
        writes: usize,
        fail_read: Option<usize>,
        fail_write: Option<usize>,
        suspend_read: bool,
    }

    impl StreamIo for ReplayIo {
        async fn source(
            &mut self,
            _: u8,
            _: usize,
            _: &mut Vec<u8>,
        ) -> Result<(), StreamEncodeError> {
            panic!("replay must not read source pixels")
        }

        async fn read(
            &mut self,
            stream: Stream,
            at: u64,
            buf: &mut [u8],
        ) -> Result<(), StreamEncodeError> {
            assert_eq!(stream, Stream::Index);
            self.accesses.push(Access::Read(at, buf.len()));
            self.reads += 1;
            if self.suspend_read {
                core::future::pending::<()>().await;
            }
            if self.fail_read == Some(self.reads) {
                buf[0] = 0xff; // A partial read is not a consumable chunk.
                return Err(StreamEncodeError::Read(std::io::Error::new(
                    std::io::ErrorKind::UnexpectedEof,
                    "replay read failed",
                )));
            }
            buf.copy_from_slice(&self.scratch[at as usize..][..buf.len()]);
            Ok(())
        }

        async fn write(
            &mut self,
            stream: Stream,
            at: u64,
            bytes: &[u8],
        ) -> Result<(), StreamEncodeError> {
            assert_eq!(stream, Stream::Output);
            self.accesses.push(Access::Write(at, bytes.len()));
            self.writes += 1;
            let fails = self.fail_write == Some(self.writes);
            let confirmed = if fails {
                bytes.len().min(3)
            } else {
                bytes.len()
            };
            assert_eq!(at as usize, self.output.len());
            self.output.extend_from_slice(&bytes[..confirmed]);
            if fails {
                return Err(StreamEncodeError::Write(std::io::Error::new(
                    std::io::ErrorKind::BrokenPipe,
                    "replay write failed",
                )));
            }
            Ok(())
        }
    }

    fn replay_fixture(len: usize) -> (Range, ReplayIo, Vec<u8>) {
        let source: Vec<_> = (0..len).map(|i| (i % 251) as u8).collect();
        let mut range =
            Range::new(Stream::Index, 17, len as u64, "replay content changed").unwrap();
        range.len = len as u64;
        range.hash.update(&source);
        let mut scratch = vec![0xa5; 17];
        scratch.extend_from_slice(&source);
        (
            range,
            ReplayIo {
                scratch,
                output: Vec::new(),
                accesses: Vec::new(),
                reads: 0,
                writes: 0,
                fail_read: None,
                fail_write: None,
                suspend_read: false,
            },
            source,
        )
    }

    // As at every production replay site: consumption succeeds before the next
    // read/verification, and both read and consumer errors leave immediately.
    async fn copy_replay(range: &Range, io: &mut ReplayIo) -> Result<(), StreamEncodeError> {
        let mut replay = range.replay();
        let mut at = 0;
        while let Some(chunk) = replay.next(io).await? {
            io.write(Stream::Output, at, chunk).await?;
            at += chunk.len() as u64;
        }
        Ok(())
    }

    fn require_send<F: core::future::Future + Send>(future: F) -> F {
        future
    }

    #[test]
    fn checked_replay_preserves_chunk_order_and_empty_completion() {
        for len in [
            0,
            1,
            REPLAY_BYTES - 1,
            REPLAY_BYTES,
            REPLAY_BYTES + 1,
            2 * REPLAY_BYTES + 17,
        ] {
            let (range, mut io, source) = replay_fixture(len);
            ready(require_send(copy_replay(&range, &mut io))).unwrap();
            assert_eq!(io.output, source);
            let mut expected = Vec::new();
            for at in (0..len).step_by(REPLAY_BYTES) {
                let n = (len - at).min(REPLAY_BYTES);
                expected.push(Access::Read(17 + at as u64, n));
                expected.push(Access::Write(at as u64, n));
            }
            assert_eq!(io.accesses, expected);
        }
    }

    #[test]
    fn checked_replay_verifies_after_the_last_consumer_effect() {
        let (range, mut io, _) = replay_fixture(REPLAY_BYTES + 17);
        io.scratch[17 + REPLAY_BYTES] ^= 1;
        assert!(matches!(
            ready(copy_replay(&range, &mut io)),
            Err(StreamEncodeError::Codec(Error::InvalidInput(
                "replay content changed"
            )))
        ));
        // A late checksum failure is not a rollback or an early-read promise.
        assert_eq!(io.output, io.scratch[17..]);
        assert_eq!((io.reads, io.writes), (2, 2));
    }

    #[test]
    fn checked_replay_stops_on_partial_read_or_write_without_retry() {
        let (range, mut io, source) = replay_fixture(2 * REPLAY_BYTES + 17);
        io.fail_read = Some(2);
        let error = ready(copy_replay(&range, &mut io)).unwrap_err();
        assert!(
            matches!(error, StreamEncodeError::Read(e) if e.kind() == std::io::ErrorKind::UnexpectedEof)
        );
        assert_eq!(io.output, source[..REPLAY_BYTES]);
        assert_eq!((io.reads, io.writes), (2, 1));

        let (range, mut io, source) = replay_fixture(2 * REPLAY_BYTES + 17);
        io.fail_write = Some(2);
        let error = ready(copy_replay(&range, &mut io)).unwrap_err();
        assert!(
            matches!(error, StreamEncodeError::Write(e) if e.kind() == std::io::ErrorKind::BrokenPipe)
        );
        assert_eq!(io.output, source[..REPLAY_BYTES + 3]);
        assert_eq!((io.reads, io.writes), (2, 2));
    }

    #[test]
    fn checked_replay_cannot_resume_an_interrupted_read() {
        use core::task::{Context, Poll, Waker};
        let (range, mut io, _) = replay_fixture(17);
        let mut replay = range.replay();
        io.suspend_read = true;
        {
            let mut next = core::pin::pin!(replay.next(&mut io));
            assert!(matches!(
                core::future::Future::poll(next.as_mut(), &mut Context::from_waker(Waker::noop())),
                Poll::Pending
            ));
        }
        io.suspend_read = false;
        assert!(matches!(
            ready(replay.next(&mut io)),
            Err(StreamEncodeError::Codec(Error::Corrupt(
                "bounded replay failed"
            )))
        ));
        assert_eq!((io.reads, io.writes), (1, 0));
    }

    #[test]
    fn native_store_future_is_send_and_commits_each_answered_record_once() {
        use core::task::{Context, Poll, Waker};
        let plan = prepare_plan(
            &ImageInfo::new(129, 97, Channels::Rgb, SampleType::U8),
            &LossyConfig::default(),
        )
        .unwrap()
        .plan;
        let mail = std::sync::Arc::new(std::sync::Mutex::new(Mailbox {
            request: Request::Idle,
            answered: false,
        }));
        let mut port = Port {
            mail: mail.clone(),
            spare: Vec::new(),
            #[cfg(feature = "lab")]
            output_limit: None,
        };
        let mut drive = Drive {
            x: &mut port,
            p: &plan,
            failure: None,
            spool: Range::new(Stream::Index, 0, 64, "stored record changed").unwrap(),
            exact_at: Vec::new(),
            dc_at: Vec::new(),
            index: None,
            sum: None,
            end: 0,
            data_len: 0,
            v4: None,
            v4_directory: crate::v4::DirectoryPlacement::Tail,
        };
        let record = [3u8, 1, 4, 1, 5];
        for kind in [Spooled::Exact, Spooled::Dc] {
            let offset = drive.spool.len;
            {
                // Compile the concrete native Port future as Send, then suspend
                // and answer its real mailbox request without an async closure.
                let mut store = core::pin::pin!(require_send(drive.store(kind, &record)));
                let mut context = Context::from_waker(Waker::noop());
                assert!(matches!(
                    core::future::Future::poll(store.as_mut(), &mut context),
                    Poll::Pending
                ));
                {
                    let mut mail = mail.lock().unwrap();
                    match &mail.request {
                        Request::Write { stream, at, buf } => {
                            assert_eq!(*stream, Stream::Index);
                            assert_eq!(*at, offset);
                            assert_eq!(buf.as_slice(), &record[..]);
                        }
                        _ => panic!("store must yield one index write"),
                    }
                    mail.answered = true;
                }
                assert!(matches!(
                    core::future::Future::poll(store.as_mut(), &mut context),
                    Poll::Ready(Ok(()))
                ));
            }
            assert_eq!(drive.spool.len, offset + record.len() as u64);
        }
        let digest = crate::checksum::digest_of(crate::HashAlgorithm::Xxh3_64, [&record[..]]);
        assert_eq!(drive.exact_at, [(0, record.len(), digest)]);
        assert_eq!(drive.dc_at, [(record.len() as u64, record.len(), digest)]);
        assert!(drive.failure.is_none());
    }

    fn session() -> Session {
        SessionPlan::new(
            ImageInfo::new(129, 97, Channels::Rgb, SampleType::U8),
            Metadata::default(),
            LossyConfig::default(),
            StreamIndex::V4 {
                directory: crate::v4::DirectoryPlacement::Tail,
                capacity: 0,
            },
            64 << 20,
        )
        .unwrap()
        .start()
        .unwrap()
    }

    fn released(session: &Session) {
        assert!(session.run.is_none());
        assert!(session.held.is_none());
        assert_eq!(std::sync::Arc::strong_count(&session.mail), 1);
        let mail = session.mail.lock().unwrap_or_else(|e| e.into_inner());
        assert!(matches!(mail.request, Request::Idle));
    }

    #[test]
    fn caller_failure_releases_suspended_native_state_before_next_step() {
        let mut session = session();
        assert!(matches!(session.step().unwrap(), Step::Rows { .. }));
        assert!(session.held.is_some());
        session.fail(StreamEncodeError::Codec(Error::Cancelled));
        released(&session);
        assert!(matches!(
            session.step(),
            Err(StreamEncodeError::Codec(Error::Cancelled))
        ));
        assert!(session.step().is_err());
        released(&session);
    }

    #[test]
    fn poisoned_mailbox_fails_and_releases_payload_without_resuming_native_work() {
        let mut session = session();
        assert!(matches!(session.step().unwrap(), Step::Rows { .. }));
        let mail = session.mail.clone();
        let panic = std::panic::catch_unwind(|| {
            let mut mail = mail.lock().unwrap();
            mail.request = Request::Rows {
                pass: 255,
                y0: 0,
                buf: vec![7; 64],
            };
            panic!("deliberate mailbox poison");
        });
        assert!(panic.is_err());
        drop(mail);
        assert!(matches!(
            session.step(),
            Err(StreamEncodeError::Codec(Error::Corrupt(
                "bounded session mailbox poisoned"
            )))
        ));
        released(&session);
        assert!(session.step().is_err());
        released(&session);
    }

    #[test]
    fn native_sample_error_releases_state_and_cannot_be_cleared() {
        let info = ImageInfo::new(129, 97, Channels::Rgb, SampleType::U8)
            .with_significant_bits(&[5; 3])
            .unwrap();
        let mut session = SessionPlan::new(
            info,
            Metadata::default(),
            LossyConfig::default(),
            StreamIndex::V4 {
                directory: crate::v4::DirectoryPlacement::Tail,
                capacity: 0,
            },
            64 << 20,
        )
        .unwrap()
        .start()
        .unwrap();
        match session.step().unwrap() {
            Step::Rows { rows, .. } => rows.fill(255),
            _ => panic!("expected source request"),
        }
        assert!(matches!(
            session.step(),
            Err(StreamEncodeError::Codec(Error::InvalidInput(
                "sample exceeds declared significant-bit range"
            )))
        ));
        released(&session);
        session.fail(StreamEncodeError::Codec(Error::Cancelled));
        assert!(matches!(
            session.step(),
            Err(StreamEncodeError::Codec(Error::Corrupt(_)))
        ));
        released(&session);
    }
}

#[cfg(all(test, feature = "std"))]
mod retained_preparation_tests {
    use super::super::*;

    #[test]
    fn native_preparation_defers_conversion_tables_until_startup() {
        let info = ImageInfo::new(65, 33, Channels::Rgb, SampleType::U16)
            .with_significant_bits(&[10, 10, 10])
            .unwrap();
        let cfg = LossyConfig::new(70.0).with_effort(0.0);
        let prepared = prepare_plan(&info, &cfg).unwrap();
        assert!(prepared.precision_input);
        assert!(prepared.plan.lut16.is_empty());
        assert!(prepared.plan.input.is_none());
        let materialized = prepared.materialize().unwrap();
        assert!(materialized.input.is_some());
    }
}

#[cfg(all(test, feature = "std", feature = "lab"))]
mod one_pass_retained_plan_tests {
    use super::super::*;

    #[test]
    fn retained_one_pass_modes_defer_tables_and_keep_exact_geometry_and_budget() {
        for bits in [8, 10, 12, 16] {
            let sample = if bits == 8 {
                SampleType::U8
            } else {
                SampleType::U16
            };
            let info = ImageInfo::new(65, 129, Channels::Rgb, sample)
                .with_significant_bits(&[bits; 3])
                .unwrap();
            let mut cfg = LossyConfig::new(70.0).with_effort(0.0);
            cfg.stripe_block_rows = 8;
            let deferred = prepare_plan(&info, &cfg).unwrap();
            assert_eq!(
                plan_working_bytes(&deferred.plan).unwrap(),
                plan_working_bytes(&plan(&info, &cfg).unwrap()).unwrap()
            );
            for budgeted in [false, true] {
                let metadata = Metadata {
                    xmp: Some(b"retained one-pass".to_vec()),
                    ..Metadata::default()
                };
                let pointer = metadata.xmp.as_ref().unwrap().as_ptr();
                let prepared = if budgeted {
                    SessionPlan::budgeted(
                        info.clone(),
                        metadata,
                        cfg.clone(),
                        64 << 20,
                        64 << 20,
                        one_pass::rate::Limits {
                            frame_bytes: 64 << 20,
                            band_record_bytes: 64 << 20,
                        },
                    )
                } else {
                    SessionPlan::one_pass(info.clone(), metadata, cfg.clone(), 64 << 20, 64 << 20)
                }
                .unwrap();
                assert_eq!(prepared.passes(), (1, 1, 64));
                assert!(prepared.preparation.plan.lut16.is_empty());
                assert!(prepared.preparation.plan.input.is_none());
                assert_eq!(prepared.metadata().xmp.as_ref().unwrap().as_ptr(), pointer);
                let mut session = prepared.start().unwrap();
                assert_eq!(session.passes(), (1, 1, 64));
                assert!(matches!(
                    session.step().unwrap(),
                    Step::Rows { pass: 2, y0: 0, .. }
                ));
            }
            assert!(
                SessionPlan::one_pass(info.clone(), Metadata::default(), cfg.clone(), 64 << 20, 1)
                    .is_err()
            );
            assert!(
                SessionPlan::budgeted(
                    info,
                    Metadata::default(),
                    cfg.clone(),
                    64 << 20,
                    1,
                    one_pass::rate::Limits {
                        frame_bytes: 64 << 20,
                        band_record_bytes: 64 << 20
                    }
                )
                .is_err()
            );
        }
    }
}
