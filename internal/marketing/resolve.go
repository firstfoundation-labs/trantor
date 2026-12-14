package marketing

import (
	"firstfoundation.si/trantor/internal/scoreboard"
	"firstfoundation.si/trantor/internal/slackenv"
)

// resolve.go — the #marketing channel/token resolution, mirroring internal/benchpost so one
// gitignored .env.slack.local configures every workspace. The channel id is NEVER a tracked
// default (the scrubbing convention): ResolveChannel returns "" when unset so a caller
// requires an explicit --channel. The token falls back to the scoreboard token (one bot
// serves the workspace), but the channel never falls back — a marketing post must go to the
// marketing channel, never silently to #scoreboard.

var (
	tokenEnvs   = []string{"TRANTOR_MARKETING_TOKEN"}
	channelEnvs = []string{"TRANTOR_MARKETING_CHANNEL"}
)

// ResolveToken applies the documented order: TRANTOR_MARKETING_TOKEN env, then a
// TRANTOR_MARKETING_TOKEN= line in .env.slack.local, then a FALLBACK to the scoreboard token
// (TRANTOR_SCOREBOARD_TOKEN / its .env.slack.local line). Returns "" if none found. It falls
// back only to the scoreboard token, never to the lab SLACK_BOT_TOKEN (scoreboard.ResolveToken
// already refuses that fall-through).
func ResolveToken() string {
	return slackenv.Resolve(tokenEnvs[0], scoreboard.ResolveToken)
}

// ResolveChannel returns the marketing channel id from TRANTOR_MARKETING_CHANNEL, then a
// TRANTOR_MARKETING_CHANNEL= line in .env.slack.local. Returns "" if none found so a caller can
// require an explicit --channel (the real id is never a tracked default).
func ResolveChannel() string {
	return slackenv.Lookup(channelEnvs[0]).Value
}
