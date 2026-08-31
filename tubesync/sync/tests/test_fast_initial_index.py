import logging
from collections import deque
from datetime import timedelta
from types import SimpleNamespace
from unittest.mock import patch

from django.test import SimpleTestCase, TestCase, override_settings
from django.utils import timezone

from common.models import TaskHistory
from sync.models import Media, Source
from sync.tasks import (
    _index_source,
    bootstrap_source,
    download_media_metadata,
    get_media_metadata_task,
    index_source,
)
from sync.youtube import _download_sleep_options, get_media_info


class FastInitialIndexUnitTestCase(SimpleTestCase):

    def setUp(self):
        logging.disable(logging.CRITICAL)

    def test_newest_first_index_keeps_and_orders_the_latest_entries(self):
        source = Source(index_videos=True, index_streams=False)
        response = [
            {'id': 'newest'},
            {'id': 'second-newest'},
            {'id': 'older'},
        ]

        with patch.object(source, 'get_index', return_value=response) as get_index:
            entries = source.index_media(max_entries=2, newest_first=True)

        self.assertEqual(
            [entry['id'] for entry in entries],
            ['newest', 'second-newest'],
        )
        get_index.assert_called_once_with('videos', max_entries=2)

    def test_first_download_bypasses_the_upstream_random_sleep(self):
        self.assertEqual(_download_sleep_options(start_immediately=True), {
            'sleep_interval': 0,
            'max_sleep_interval': 0,
        })

    @patch('sync.youtube.get_yt_opts', return_value={})
    @patch('sync.youtube.yt_dlp.parse_options')
    @patch('sync.youtube.yt_dlp.YoutubeDL')
    def test_partial_playlist_extraction_stops_after_the_bootstrap_entries(
        self,
        youtube_dl,
        parse_options,
        _get_yt_opts,
    ):
        parse_options.return_value.options = SimpleNamespace(
            paths={},
            extractor_args={},
            postprocessors=[],
        )
        extractor = youtube_dl.return_value.__enter__.return_value
        extractor.extract_info.return_value = {
            'id': 'channel-id',
            'entries': [{'id': 'newest'}],
        }

        response = get_media_info('https://example.com/channel/videos', max_entries=3)

        options = youtube_dl.call_args.args[0]
        self.assertEqual(options['playlistend'], 3)
        self.assertTrue(options['simulate'])
        self.assertFalse(options['allow_playlist_files'])
        self.assertFalse(options['check_formats'])
        self.assertFalse(options['writeinfojson'])
        self.assertEqual(options['postprocessors'], [])
        self.assertEqual(response['entries'], [{'id': 'newest'}])


class FastInitialIndexTaskTestCase(TestCase):

    def setUp(self):
        logging.disable(logging.CRITICAL)

    @patch.object(TaskHistory, 'schedule')
    def test_only_newest_eligible_media_skips_sleep_for_first_download(self, _schedule):
        source = Source.objects.create(
            key='first-download-source-key',
            name='first-download-source',
            directory='first-download-source',
        )
        now = timezone.now()
        older = Media(
            source=source,
            key='older-video',
            can_download=True,
            published=now - timedelta(days=1),
        )
        newest = Media(
            source=source,
            key='newest-video',
            can_download=True,
            published=now,
        )
        Media.objects.bulk_create([older, newest])

        self.assertFalse(older.is_first_source_download)
        self.assertTrue(newest.is_first_source_download)

        older.downloaded = True
        Media.objects.filter(pk=older.pk).update(downloaded=True)
        self.assertFalse(newest.is_first_source_download)

    @override_settings(
        INITIAL_SOURCE_TASK_DELAY=2,
        INITIAL_SOURCE_TASK_PRIORITY=100,
    )
    @patch.object(TaskHistory, 'schedule')
    def test_initial_metadata_is_scheduled_ahead_of_existing_downloads(self, schedule):
        source = Source.objects.create(
            key='priority-source-key',
            name='priority-source',
            directory='priority-source',
        )
        schedule.reset_mock()

        media = Media.objects.create(
            source=source,
            key='priority-video',
            published=timezone.now(),
            title='Priority video',
        )

        metadata_calls = [
            call for call in schedule.call_args_list
            if call.args and call.args[0] is download_media_metadata
        ]
        self.assertEqual(len(metadata_calls), 1, schedule.call_args_list)
        metadata_call = metadata_calls[0]
        self.assertEqual(metadata_call.args[1], str(media.pk))
        self.assertEqual(metadata_call.kwargs['delay'], 2)
        self.assertEqual(metadata_call.kwargs['priority'], 100)

    @override_settings(MAX_RUN_TIME=3600)
    @patch.object(TaskHistory, 'schedule')
    def test_queued_metadata_task_is_detected_before_execution(self, _schedule):
        source = Source.objects.create(
            key='queued-task-source-key',
            name='queued-task-source',
            directory='queued-task-source',
        )
        media = Media.objects.create(source=source, key='queued-video')
        task = TaskHistory.objects.create(
            name='sync.tasks.download_media_metadata',
            task_id='c78953a9-cf00-4c80-ae91-745d5744311c',
            task_params=[[str(media.pk)], '{}'],
            start_at=None,
        )

        self.assertEqual(get_media_metadata_task(str(media.pk)), task)

    @override_settings(
        INITIAL_SOURCE_TASK_DELAY=2,
        INITIAL_SOURCE_TASK_PRIORITY=100,
    )
    def test_partial_index_promotes_metadata_without_advancing_full_crawl(self):
        with patch.object(TaskHistory, 'schedule') as schedule, \
             patch('sync.tasks.cleanup_completed_tasks'), \
             patch('sync.tasks.cleanup_old_media'), \
             patch('sync.tasks.cleanup_removed_media') as cleanup_removed_media, \
             patch('sync.tasks.get_first_task', return_value=None), \
             patch(
                 'sync.tasks.get_media_metadata_task',
                 return_value=SimpleNamespace(priority=65),
             ), \
             patch('sync.tasks.download_media_image'), \
             patch('sync.tasks.migrate_to_metadata') as migrate_to_metadata, \
             patch('sync.tasks.huey_lock_task') as huey_lock_task:
            huey_lock_task.side_effect = lambda *args, **kwargs: SimpleNamespace(acquired=False)
            source = Source.objects.create(
                key='partial-source-key',
                name='partial-source',
                directory='partial-source',
                download_media=False,
            )
            with patch.object(Source, 'index_media', return_value=deque([{
                'id': 'newest-video',
                'title': 'Newest video',
                'ie_key': 'Youtube',
            }])):
                result = _index_source(
                    str(source.pk),
                    max_entries=3,
                    newest_first=True,
                    partial=True,
                    task_name='bootstrap_source',
                )

        source.refresh_from_db()
        self.assertTrue(result)
        self.assertIsNone(source.last_crawl)
        cleanup_removed_media.assert_not_called()
        migrate_to_metadata.call_local.assert_called_once()
        self.assertTrue(Media.objects.filter(source=source, key='newest-video').exists())
        metadata_calls = [
            call for call in schedule.call_args_list
            if call.args and call.args[0] is download_media_metadata
        ]
        self.assertEqual(len(metadata_calls), 1, schedule.call_args_list)
        self.assertEqual(metadata_calls[0].kwargs['delay'], 2)
        self.assertEqual(metadata_calls[0].kwargs['priority'], 100)

    @override_settings(
        INITIAL_SOURCE_INDEX_ENTRIES=4,
        INITIAL_SOURCE_FULL_INDEX_DELAY=45,
    )
    @patch.object(TaskHistory, 'schedule')
    @patch('sync.tasks._index_source', return_value=True)
    def test_bootstrap_queues_full_index_after_newest_first_pass(
        self,
        index_source_impl,
        schedule,
    ):
        source = Source.objects.create(
            key='fast-source-key',
            name='fast-source',
            directory='fast-source',
        )
        schedule.reset_mock()

        result = bootstrap_source.call_local(str(source.pk))

        self.assertTrue(result)
        index_source_impl.assert_called_once_with(
            str(source.pk),
            max_entries=4,
            newest_first=True,
            partial=True,
            task_name='bootstrap_source',
        )
        schedule.assert_called_once_with(
            index_source,
            str(source.pk),
            delay=45,
            remove_duplicates=True,
            vn_fmt='Index remaining media from source "{}"',
            vn_args=(source.name,),
        )
