//go:build trantor_marketing

package gateway

import (
	"context"
	"time"

	"firstfoundation.si/trantor/internal/marketing"
	"firstfoundation.si/trantor/internal/scoreboard"
)

func init() {
	RegisterMarketingTickHook(defaultMarketingTick)
}

func defaultMarketingTick(ctx context.Context, logf func(string, ...any)) error {
	ch := marketing.ResolveChannel()
	if ch == "" {
		return nil
	}
	client, err := scoreboard.NewClient(marketing.ResolveToken())
	if err != nil {
		return nil
	}
	opts := marketing.Opts{
		Root:   ".",
		Source: "serve",
		Poster: marketingLoopPoster{client: client, channel: ch},
	}
	res, err := opts.Tick(ctx, time.Now())
	if err != nil {
		return err
	}
	if res.Status == "posted" && logf != nil {
		logf("trantor marketing: posted %d witnessed ship(s) to #marketing ts=%s", res.NewShips, res.PostedTS)
	}
	return nil
}

type marketingLoopPoster struct {
	client  *scoreboard.Client
	channel string
}

func (p marketingLoopPoster) PostArtifact(ctx context.Context, a marketing.Artifact) (string, error) {
	return p.client.PostWithUpdate(ctx, p.channel, scoreboard.Update{Title: a.DedupeKey}, a.Text(), a.Blocks())
}
